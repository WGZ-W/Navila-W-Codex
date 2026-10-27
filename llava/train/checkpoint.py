"""Validation for NaVILA checkpoints saved as separate model components."""

import json
from pathlib import Path
from typing import Iterable


def _require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Incomplete split checkpoint: missing or empty file {path}")


def _require_hf_weights(directory: Path) -> None:
    _require_file(directory / "config.json")
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = directory / name
        if path.is_file():
            _require_file(path)
            return
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = directory / name
        if index_path.is_file():
            with index_path.open(encoding="utf-8") as handle:
                shards = set(json.load(handle).get("weight_map", {}).values())
            if not shards:
                raise ValueError(f"Incomplete split checkpoint: empty weight map in {index_path}")
            for shard in shards:
                shard_path = directory / shard
                if shard_path.resolve().parent != directory.resolve():
                    raise ValueError(f"Invalid checkpoint shard path in {index_path}: {shard}")
                _require_file(shard_path)
            return
    raise ValueError(f"Incomplete split checkpoint: no model weights found in {directory}")


def validate_split_checkpoint(
    checkpoint_path: str, world_size: int = 1, required_components: Iterable[str] = ()
) -> set[str]:
    """Validate files without allocating another copy of the model weights.

    The model constructor loads component tensors. This check makes sure it
    could not have silently initialized a missing optional branch from scratch,
    and that Trainer can subsequently restore all DDP training state.
    """
    root = Path(checkpoint_path).expanduser().resolve()
    _require_file(root / "config.json")
    with (root / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    components = {"llm", "vision_tower", "mm_projector"}
    if config.get("enable_action_head", False):
        components.add("action_head")
    if config.get("enable_history_mamba", False):
        components.update(("history_mamba", "history_projector"))
    components.update(required_components)
    extra_weights = {
        "action_head": "pytorch_model.bin",
        "history_mamba": "history_mamba.pth",
        "history_projector": "pytorch_model.bin",
    }
    for name in sorted(components):
        if name in extra_weights:
            _require_file(root / name / extra_weights[name])
        else:
            # Embedded configs are resolved against this checkpoint by
            # get_model_config(). Strings could instead load a different model.
            if not isinstance(config.get(f"{name}_cfg"), dict):
                raise ValueError(f"Split checkpoint must embed {name}_cfg in {root / 'config.json'}")
            _require_hf_weights(root / name)

    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt"):
        _require_file(root / name)
    with (root / "trainer_state.json").open(encoding="utf-8") as handle:
        state = json.load(handle)
    step = state.get("global_step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"Invalid global_step in {root / 'trainer_state.json'}: {step}")
    rng_files = ["rng_state.pth"] if world_size == 1 else [f"rng_state_{rank}.pth" for rank in range(world_size)]
    for name in rng_files:
        _require_file(root / name)
    return components
