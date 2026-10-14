#!/usr/bin/env python3
"""Build completion-classifier JSONL from RLDS and subgoal decompositions.

When an annotation JSONL is supplied, it must contain episode_id, step_index,
and subgoal.  Without one, max_steps-proportional segments provide an initial
pseudo-label baseline.  The last ``positive_window`` frames of each contiguous
segment are completion events.  Run this offline; SigLIP is never part of
classifier training or NaVILA action-head training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from llava.model.action_head import action_vector_to_id
from llava.navigation.schemas import Subgoal, load_decomposition
from llava.navigation.subgoal_scorer import SigLIPSubgoalScorer


def load_annotations(path: Path):
    annotations = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                key = (str(item["episode_id"]), int(item["step_index"]))
                subgoal = Subgoal.from_dict(item["subgoal"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid annotation at line {line_number}: {error}") from error
            if key in annotations:
                raise ValueError(f"duplicate annotation for {key}")
            annotations[key] = subgoal
    if not annotations:
        raise ValueError(f"annotation file is empty: {path}")
    return annotations


def label_completion_windows(rows, positive_window: int):
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and rows[end]["subgoal_id"] == rows[start]["subgoal_id"]:
            end += 1
        positive_start = max(start, end - positive_window)
        for index in range(start, end):
            rows[index]["label"] = int(index >= positive_start)
        start = end


def scheduled_subgoal(subgoals, step_index: int, num_steps: int):
    total_budget = sum(subgoal.max_steps for subgoal in subgoals)
    position = (step_index + 0.5) * total_budget / num_steps
    cumulative = 0
    for subgoal in subgoals:
        cumulative += subgoal.max_steps
        if position < cumulative:
            return subgoal
    return subgoals[-1]


def build(args) -> int:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    annotations = load_annotations(args.annotations) if args.annotations is not None else None
    scorer = SigLIPSubgoalScorer(args.siglip_model_path, device=args.device)
    builder = tfds.builder("vln_history", data_dir=str(args.data_root))
    episodes = builder.as_dataset(split=args.split, shuffle_files=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as output:
        for episode_number, episode in enumerate(tfds.as_numpy(episodes)):
            if episode_number % args.num_workers != args.worker_index:
                continue
            episode_id = str(int(episode["episode_metadata"]["episode_id"]))
            decomposition_path = args.decomposition_root / f"{episode_id}.json"
            if not decomposition_path.is_file():
                if args.skip_missing:
                    continue
                raise FileNotFoundError(f"missing decomposition: {decomposition_path}")
            steps = list(episode["steps"])
            if not steps:
                continue
            instruction = steps[0]["language_instruction"]
            if isinstance(instruction, bytes):
                instruction = instruction.decode("utf-8")
            decomposition = load_decomposition(decomposition_path, expected_instruction=instruction)
            subgoal_indices = {subgoal.id: index for index, subgoal in enumerate(decomposition.subgoals)}
            rows = []
            for step_index, step in enumerate(steps):
                subgoal = (
                    annotations.get((episode_id, step_index))
                    if annotations is not None
                    else scheduled_subgoal(decomposition.subgoals, step_index, len(steps))
                )
                if subgoal is None:
                    if args.skip_missing:
                        continue
                    raise KeyError(f"missing annotation for episode={episode_id}, step={step_index}")
                try:
                    index = subgoal_indices[subgoal.id]
                except KeyError as error:
                    raise ValueError(f"unknown subgoal {subgoal.id!r} in episode {episode_id}") from error
                next_subgoal = decomposition.subgoals[index + 1] if index + 1 < len(decomposition.subgoals) else None
                image = Image.fromarray(step["observation"]["image_1"]).convert("RGB")
                score_current, score_next = scorer.score(image, subgoal, next_subgoal)
                rows.append(
                    {
                        "episode_id": episode_id,
                        "subgoal_id": subgoal.id,
                        "step_index": step_index,
                        "score_current": score_current,
                        "score_next": score_next,
                        "action_id": action_vector_to_id(step["action"]),
                        "is_final": next_subgoal is None,
                        "max_steps": subgoal.max_steps,
                    }
                )
            label_completion_windows(rows, args.positive_window)
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Optional visual-alignment JSONL; defaults to max_steps-proportional pseudo labels",
    )
    parser.add_argument("--decomposition-root", type=Path, required=True)
    parser.add_argument("--siglip-model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="train")
    parser.add_argument("--positive-window", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    if args.positive_window <= 0 or args.num_workers <= 0:
        parser.error("positive-window and num-workers must be positive")
    if not 0 <= args.worker_index < args.num_workers:
        parser.error("worker-index must be in [0, num-workers)")
    print(f"wrote {build(args)} examples to {args.output}")


if __name__ == "__main__":
    main()
