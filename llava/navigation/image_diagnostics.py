"""Opt-in snapshots of simulator frames and the tensors actually consumed by NaVILA."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


class ImageInputRecorder:
    def __init__(self, root: Path, max_frames: int = 16):
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        self.root = Path(root)
        self.max_frames = max_frames

    @staticmethod
    def _write_json(path, value):
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    @staticmethod
    def _array_stats(array):
        return {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "min": float(array.min()),
            "max": float(array.max()),
            "mean": float(array.mean()),
            "std": float(array.std()),
            "channel_mean": array.mean(axis=(0, 1)).tolist(),
            "channel_std": array.std(axis=(0, 1)).tolist(),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }

    def observe(self, episode_id, native_step, observation, image, rgb_order):
        """Record each bounded native observation, including terminal observations."""
        if native_step >= self.max_frames:
            return
        folder = self.root / str(episode_id) / f"frame-{native_step:06d}"
        if folder.exists():
            return
        folder.mkdir(parents=True)
        raw = np.asarray(observation["rgb"])
        np.save(folder / "raw_channels.npy", raw, allow_pickle=False)
        Image.fromarray(raw).save(folder / "raw_as_rgb.png")
        image.save(folder / "policy_rgb.png")
        self._write_json(
            folder / "observation.json",
            {
                "native_step": native_step,
                "rgb_order": rgb_order,
                "rgb_valid": observation.get("rgb_valid", True),
                "terminal_rgb_fallback": observation.get("terminal_rgb_fallback", False),
                "raw": self._array_stats(raw),
                "policy_rgb": self._array_stats(np.asarray(image)),
                "note": "raw_as_rgb interprets unmodified channels as RGB; policy_rgb is passed to predict_action. "
                "A frame is used for policy inference only if a matching decision directory exists.",
            },
        )

    @staticmethod
    def _preview(tensor, processor):
        """Invert processor normalization/rescaling without per-image contrast stretching."""
        pixels = tensor.float().clone()
        if getattr(processor, "do_normalize", True):
            mean = torch.as_tensor(processor.image_mean).reshape(-1, 1, 1)
            std = torch.as_tensor(processor.image_std).reshape(-1, 1, 1)
            pixels = pixels * std + mean
        if getattr(processor, "do_rescale", True):
            factor = float(getattr(processor, "rescale_factor", 1 / 255))
            if factor <= 0:
                raise ValueError("Cannot invert a nonpositive image rescale factor")
            pixels = pixels * (1.0 / factor)
        return Image.fromarray(pixels.clamp(0, 255).round().byte().permute(1, 2, 0).numpy())

    def _save_tensor(self, folder, name, value, processor):
        # Keep the original dtype in .pt; BF16 cannot be exported directly as a NumPy array.
        cpu = value.detach().cpu()
        torch.save(cpu, folder / f"{name}.pt")
        floats = cpu.float()
        finite = torch.isfinite(floats)
        valid = floats[finite]
        record = {
            "file": f"{name}.pt",
            "shape": list(cpu.shape),
            "dtype": str(cpu.dtype),
            "source_device": str(value.device),
            "all_finite": bool(finite.all()),
            "min": float(valid.min()) if valid.numel() else None,
            "max": float(valid.max()) if valid.numel() else None,
            "mean": float(valid.mean()) if valid.numel() else None,
            "std": float(valid.std(unbiased=False)) if valid.numel() else None,
            "previews": [],
        }
        if cpu.ndim >= 3 and cpu.shape[-3] == 3 and record["all_finite"]:
            for index, frame in enumerate(cpu.reshape(-1, *cpu.shape[-3:])):
                filename = f"{name}-frame-{index:02d}.png"
                self._preview(frame, processor).save(folder / filename)
                record["previews"].append(filename)
        return record

    @contextmanager
    def capture(self, policy, *, episode_id, native_step, decision_index, instruction, history, mask):
        """Attach temporary read-only hooks; perform no additional model forward pass."""
        if native_step >= self.max_frames or decision_index >= self.max_frames:
            yield
            return
        folder = self.root / str(episode_id) / f"decision-{decision_index:06d}-step-{native_step:06d}"
        folder.mkdir(parents=True, exist_ok=False)
        tower = policy.get_vision_tower()
        processor = tower.image_processor
        # Hook the actual vision model, after wrapper casting/multiscale splitting.
        target = getattr(tower, "vision_tower", tower)
        fields = (
            "do_resize",
            "size",
            "do_center_crop",
            "crop_size",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
        )
        metadata = {
            "episode_id": str(episode_id),
            "native_step": native_step,
            "decision_index": decision_index,
            "instruction": instruction,
            "vision_module": type(target).__name__,
            "processor": {name: getattr(processor, name) for name in fields if hasattr(processor, name)},
            "selected_history_count": len(history),
            "requested_history_mask": mask,
            "current_inputs": [],
            "history_inputs": [],
        }
        for index, frame in enumerate(history):
            frame.save(folder / f"selected_history-{index:02d}.png")
        handles = []

        def current_hook(module, args, kwargs):
            value = args[0] if args else kwargs.get("pixel_values", kwargs.get("images"))
            if not torch.is_tensor(value):
                raise TypeError("Vision diagnostic expected a tensor input")
            name = f"current_input-{len(metadata['current_inputs']):02d}"
            metadata["current_inputs"].append(self._save_tensor(folder, name, value, processor))

        def history_hook(module, args, kwargs):
            value = args[0] if args else kwargs["images"]
            name = f"history_input-{len(metadata['history_inputs']):02d}"
            record = self._save_tensor(folder, name, value, processor)
            valid_mask = args[1] if len(args) > 1 else kwargs.get("valid_mask")
            record["valid_mask"] = valid_mask.detach().cpu().tolist() if valid_mask is not None else None
            metadata["history_inputs"].append(record)

        def action_hook(module, args, output):
            logits = output.detach().float().cpu()
            if logits.ndim != 2 or logits.shape[-1] not in (8, 10):
                raise ValueError("Expected eight or ten action logits for image diagnostics")
            self._write_json(
                folder / "action_probabilities.json",
                {
                    "logits": logits.tolist(),
                    "probabilities": logits.softmax(-1).tolist(),
                    "predicted_action": logits.argmax(-1).tolist(),
                },
            )

        try:
            handles.append(target.register_forward_pre_hook(current_hook, with_kwargs=True))
            history_module = policy.get_history_mamba()
            if history_module is not None:
                handles.append(history_module.register_forward_pre_hook(history_hook, with_kwargs=True))
            handles.append(policy.get_action_head().register_forward_hook(action_hook))
            yield
        finally:
            for handle in handles:
                handle.remove()
            self._write_json(folder / "metadata.json", metadata)
            frame_dir = folder.parent / f"frame-{native_step:06d}"
            previews = metadata["current_inputs"]
            if previews and previews[0]["previews"] and frame_dir.is_dir():
                self._comparison(
                    folder,
                    [frame_dir / "raw_as_rgb.png", frame_dir / "policy_rgb.png", folder / previews[0]["previews"][0]],
                )

    @staticmethod
    def _comparison(folder, paths):
        canvas = Image.new("RGB", (384 * 3, 288 + 32), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (path, label) in enumerate(
            zip(paths, ("Raw channels as RGB", "RGB passed to policy", "Vision tensor (denormalized)"))
        ):
            with Image.open(path) as source:
                tile = ImageOps.contain(source.convert("RGB"), (384, 288))
                canvas.paste(tile, (index * 384 + (384 - tile.width) // 2, 32 + (288 - tile.height) // 2))
            draw.text((index * 384 + 8, 8), label, fill="black")
        canvas.save(folder / "comparison.png")
