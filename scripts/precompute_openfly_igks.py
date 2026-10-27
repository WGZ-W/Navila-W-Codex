#!/usr/bin/env python3
"""Precompute IGKS indices for every raw OpenFly RLDS step, including STOP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-num-frames", type=int, default=4)
    parser.add_argument("--threshold-scale", type=float, default=0.5)
    parser.add_argument("--redundancy-threshold", type=float, default=0.9)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--bert-model-path", required=True)
    parser.add_argument("--noun-classifier-path", required=True)
    parser.add_argument("--siglip-model-path", required=True)
    parser.add_argument("--detector-model-path", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.history_num_frames <= 0:
        parser.error("--history-num-frames must be positive")

    import tensorflow as tf
    import tensorflow_datasets as tfds
    from PIL import Image

    from llava.data.openfly import OpenFlyRLDSActionDataset
    from llava.igks import IGKSConfig, IGKSSelector
    from llava.igks.cache import build_cache_metadata, write_cache_record

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass

    data_path = args.data_root / "vln_history"
    _, version_dir = OpenFlyRLDSActionDataset._resolve_data_root(data_path)
    expected_counts = (
        OpenFlyRLDSActionDataset._read_sample_counts(version_dir) if args.split == "train" else None
    )
    data_args = SimpleNamespace(
        history_num_frames=args.history_num_frames,
        igks_threshold_scale=args.threshold_scale,
        igks_redundancy_threshold=args.redundancy_threshold,
        igks_detector_confidence=args.detector_confidence,
        igks_device=args.device,
        igks_spacy_model=args.spacy_model,
        igks_bert_model_path=args.bert_model_path,
        igks_noun_classifier_path=args.noun_classifier_path,
        igks_siglip_model_path=args.siglip_model_path,
        igks_detector_model_path=args.detector_model_path,
    )
    metadata = build_cache_metadata(data_args, version_dir, args.split)
    selector = IGKSSelector(
        IGKSConfig(
            capacity=args.history_num_frames,
            threshold_scale=args.threshold_scale,
            redundancy_threshold=args.redundancy_threshold,
            detector_confidence=args.detector_confidence,
            spacy_model=args.spacy_model,
            bert_model_path=args.bert_model_path,
            noun_classifier_path=args.noun_classifier_path,
            siglip_model_path=args.siglip_model_path,
            detector_model_path=args.detector_model_path,
            device=args.device,
        )
    )

    builder = tfds.builder("vln_history", data_dir=str(args.data_root))
    episodes = builder.as_dataset(split=args.split, shuffle_files=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    num_episodes = 0
    with args.output.open("w", encoding="utf-8") as output:
        output.write(json.dumps({"_meta": metadata}, sort_keys=True) + "\n")
        for episode in tfds.as_numpy(episodes):
            num_episodes += 1
            episode_id = int(episode["episode_metadata"]["episode_id"])
            for step_index, step in enumerate(episode["steps"]):
                instruction = step["language_instruction"]
                if isinstance(instruction, bytes):
                    instruction = instruction.decode("utf-8")
                instruction = str(instruction).strip()
                if not instruction:
                    raise ValueError(f"Empty instruction for episode={episode_id}, step={step_index}")
                history = step["observation"]["history_images"]
                if getattr(history, "ndim", None) != 4 or history.shape[-1] != 3:
                    raise ValueError(
                        f"Invalid history_images shape {getattr(history, 'shape', None)} "
                        f"for episode={episode_id}, step={step_index}"
                    )
                frames = [Image.fromarray(frame).convert("RGB") for frame in history]
                _, _, selected_indices, _ = selector.select(
                    instruction,
                    frames,
                    frame_indices=list(range(len(frames))),
                )
                write_cache_record(
                    output,
                    episode_id,
                    step_index,
                    selected_indices,
                    len(frames),
                    args.history_num_frames,
                )
                total += 1
                if total % 1000 == 0:
                    output.flush()
                    print(f"Indexed {total} raw steps", flush=True)
    if expected_counts is not None and (total, num_episodes) != expected_counts:
        raise ValueError(
            f"Indexed {total} raw steps across {num_episodes} episodes, "
            f"but training expects {expected_counts[0]} raw steps across {expected_counts[1]} episodes. "
            "Check the RLDS statistics and sample selection before using this cache."
        )
    print(f"Wrote {total} IGKS raw-step indices across {num_episodes} episodes to {args.output}")


if __name__ == "__main__":
    main()
