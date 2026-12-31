#!/usr/bin/env python3
"""Build completion-classifier JSONL from RLDS and subgoal decompositions.

When an annotation JSONL is supplied, it must contain episode_id, step_index,
and subgoal. Without annotations, choose proportional-budget weak alignment or
monotone entropic OT. OT exports soft boundary targets and optional human-audit
contact sheets. Run this offline; SigLIP is never part of classifier training
or NaVILA action-head training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from llava.data.rlds_pipeline import RLDSPipelineConfig
from llava.model.action_head import action_vector_to_id
from llava.navigation.monotone_ot import build_alignment_cost, monotone_entropic_transport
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


def write_alignment_audit(
    path: Path,
    episode_id: str,
    instruction: str,
    subgoals,
    action_ids,
    images,
    visual_scores,
    result,
    image_dir,
    configuration,
):
    """Write machine-readable marginals and a compact image contact sheet."""
    from PIL import ImageDraw, ImageFont

    path.parent.mkdir(parents=True, exist_ok=True)
    frames = set(range(len(action_ids)))
    if len(frames) > 24:
        frames = set(round(index * (len(action_ids) - 1) / 23) for index in range(24))
    for subgoal_index in range(len(subgoals) - 1):
        boundary_step = int(result.boundary_after[:, subgoal_index].argmax())
        frames.update(
            index for index in (boundary_step - 1, boundary_step, boundary_step + 1) if 0 <= index < len(action_ids)
        )
    frames = sorted(frames)
    tile_width, tile_height, label_height, columns = 224, 150, 42, 4
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * (tile_height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for sheet_index, step_index in enumerate(frames):
        step = result.assignment[step_index]
        image = Image.fromarray(np.asarray(images[step_index], dtype=np.uint8)).convert("RGB").resize(
            (tile_width, tile_height)
        )
        x = (sheet_index % columns) * tile_width
        y = (sheet_index // columns) * (tile_height + label_height)
        sheet.paste(image, (x, y))
        draw.text(
            (x + 3, y + tile_height + 2),
            f"t={step_index} a={action_ids[step_index]} -> {subgoals[step].id} "
            f"p={result.posterior[step_index, step]:.2f}",
            fill="black",
            font=font,
        )
        draw.text(
            (x + 3, y + tile_height + 17),
            subgoals[step].action[:34].encode("ascii", "replace").decode("ascii"),
            fill="black",
            font=font,
        )
    steps = []
    for step_index, assigned_index in enumerate(result.assignment):
        steps.append(
            {
                "step_index": step_index,
                "action_id": int(action_ids[step_index]),
                "assigned_subgoal_id": subgoals[assigned_index].id,
                "posterior": {
                    subgoal.id: float(result.posterior[step_index, index])
                    for index, subgoal in enumerate(subgoals)
                },
                "visual_scores": {
                    subgoal.id: float(visual_scores[step_index, index])
                    for index, subgoal in enumerate(subgoals)
                },
                "boundary_after": {
                    subgoal.id: float(result.boundary_after[step_index, index])
                    for index, subgoal in enumerate(subgoals)
                },
                "completion_target": float(result.completion_targets[step_index, assigned_index]),
                "normalized_entropy": float(result.normalized_entropy[step_index]),
            }
        )
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{episode_id}.jpg"
    sheet.save(image_path, quality=88)
    record = {
        "episode_id": episode_id,
        "instruction": instruction,
        "subgoals": [subgoal.to_dict() for subgoal in subgoals],
        "configuration": configuration,
        "contact_sheet": str(image_path),
        "steps": steps,
    }
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def build(args) -> int:
    import tensorflow as tf
    import tensorflow_datasets as tfds

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    annotations = load_annotations(args.annotations) if args.annotations is not None else None
    alignment_method = args.alignment_method
    if alignment_method == "auto":
        alignment_method = "annotations" if annotations is not None else "budget"
    if alignment_method == "annotations" and annotations is None:
        raise ValueError("--alignment-method annotations requires --annotations")
    if alignment_method != "annotations" and annotations is not None:
        raise ValueError("--annotations can only be used with --alignment-method annotations")
    scorer = SigLIPSubgoalScorer(args.siglip_model_path, device=args.device)
    builder = tfds.builder("vln_history", data_dir=str(args.data_root))
    # Assign disjoint source splits before decoding. Each worker reads its own
    # episodes rather than decoding every episode and then discarding most.
    split = tfds.even_splits(args.split, args.num_workers)[args.worker_index]
    pipeline = RLDSPipelineConfig(cycle_length=1, prefetch=0, threadpool_size=2)
    episodes = builder.as_dataset(
        split=split,
        shuffle_files=False,
        read_config=pipeline.read_config(tf, tfds, seed=0),
        decoders={
            "steps": {"observation": {"image_2": tfds.decode.SkipDecoding(), "image_3": tfds.decode.SkipDecoding()}}
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.alignment_audit_output is not None:
        if alignment_method != "monotone_ot":
            raise ValueError("--alignment-audit-output requires --alignment-method monotone_ot")
        args.alignment_audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.alignment_audit_output.write_text("", encoding="utf-8")
    audit_quota, remainder = divmod(args.audit_episodes, args.num_workers)
    audit_quota += int(args.worker_index < remainder)
    written = audited = skipped_short = 0
    with args.output.open("w", encoding="utf-8") as output:
        for episode in tfds.as_numpy(episodes):
            episode_id = str(int(episode["episode_metadata"]["episode_id"]))
            decomposition_path = args.decomposition_root / f"{episode_id}.json"
            if not decomposition_path.is_file():
                if args.skip_missing:
                    continue
                raise FileNotFoundError(f"missing decomposition: {decomposition_path}")
            # Retain only fields consumed by the completion scorer. In
            # particular, never keep the eight decoded history frames per step.
            steps = [
                {
                    "language_instruction": step["language_instruction"],
                    "action": step["action"],
                    "observation": {"image_1": step["observation"]["image_1"]},
                }
                for step in episode["steps"]
            ]
            if not steps:
                continue
            instruction = steps[0]["language_instruction"]
            if isinstance(instruction, bytes):
                instruction = instruction.decode("utf-8")
            decomposition = load_decomposition(decomposition_path, expected_instruction=instruction)
            subgoals = decomposition.subgoals
            if alignment_method == "monotone_ot" and len(steps) < len(subgoals):
                skipped_short += 1
                print(
                    f"OT skip episode={episode_id} reason=too_few_steps steps={len(steps)} subgoals={len(subgoals)}",
                    flush=True,
                )
                continue
            subgoal_indices = {subgoal.id: index for index, subgoal in enumerate(subgoals)}
            action_ids = [action_vector_to_id(step["action"]) for step in steps]
            rows = []
            if alignment_method == "monotone_ot":
                visual_scores = np.asarray(
                    [
                        scorer.score_all(Image.fromarray(step["observation"]["image_1"]), subgoals)
                        for step in steps
                    ],
                    dtype=np.float64,
                )
                alignment_cost = build_alignment_cost(
                    visual_scores,
                    action_ids,
                    [subgoal.action for subgoal in subgoals],
                    action_weight=args.ot_action_weight,
                )
                try:
                    alignment = monotone_entropic_transport(
                        alignment_cost,
                        [subgoal.max_steps for subgoal in subgoals],
                        temperature=args.ot_temperature,
                        duration_weight=args.ot_duration_weight,
                        positive_window=args.positive_window,
                    )
                except ValueError as error:
                    raise ValueError(f"OT alignment failed for episode {episode_id}: {error}") from error
                if args.alignment_audit_output is not None and audited < audit_quota:
                    write_alignment_audit(
                        args.alignment_audit_output,
                        episode_id,
                        instruction,
                        subgoals,
                        action_ids,
                        [step["observation"]["image_1"] for step in steps],
                        visual_scores,
                        alignment,
                        args.alignment_audit_output.with_suffix("").with_name(
                            args.alignment_audit_output.stem + "_images"
                        ),
                        {
                            "method": alignment_method,
                            "temperature": args.ot_temperature,
                            "duration_weight": args.ot_duration_weight,
                            "action_weight": args.ot_action_weight,
                            "positive_window": args.positive_window,
                        },
                    )
                    audited += 1
                assigned_indices = alignment.assignment
            else:
                alignment = None
                assigned_indices = []
                for step_index in range(len(steps)):
                    if alignment_method == "annotations":
                        subgoal = annotations.get((episode_id, step_index))
                        if subgoal is None:
                            if args.skip_missing:
                                assigned_indices.append(None)
                                continue
                            raise KeyError(f"missing annotation for episode={episode_id}, step={step_index}")
                        try:
                            assigned_indices.append(subgoal_indices[subgoal.id])
                        except KeyError as error:
                            raise ValueError(f"unknown subgoal {subgoal.id!r} in episode {episode_id}") from error
                    else:
                        subgoal = scheduled_subgoal(subgoals, step_index, len(steps))
                        assigned_indices.append(subgoal_indices[subgoal.id])

            for step_index, step in enumerate(steps):
                index = assigned_indices[step_index]
                if index is None:
                    continue
                subgoal = subgoals[index]
                next_subgoal = subgoals[index + 1] if index + 1 < len(subgoals) else None
                image = Image.fromarray(step["observation"]["image_1"]).convert("RGB")
                if alignment is not None:
                    score_current = float(visual_scores[step_index, index])
                    score_next = (
                        float(visual_scores[step_index, index + 1]) if next_subgoal is not None else None
                    )
                    posterior = alignment.posterior[step_index]
                    label = float(alignment.completion_targets[step_index, index])
                    assignment_confidence = float(posterior[index])
                    label_weight = assignment_confidence * max(
                        0.1, 1.0 - float(alignment.normalized_entropy[step_index])
                    )
                else:
                    score_current, score_next = scorer.score(image, subgoal, next_subgoal)
                    label = 0.0
                    label_weight = 1.0
                rows.append(
                    {
                        "episode_id": episode_id,
                        "subgoal_id": subgoal.id,
                        "step_index": step_index,
                        "score_current": score_current,
                        "score_next": score_next,
                        "action_id": action_ids[step_index],
                        "is_final": next_subgoal is None,
                        "max_steps": subgoal.max_steps,
                        "label": label,
                        "label_weight": label_weight,
                        "alignment_method": alignment_method,
                        "ot_temperature": args.ot_temperature if alignment is not None else None,
                        "ot_duration_weight": args.ot_duration_weight if alignment is not None else None,
                        "ot_action_weight": args.ot_action_weight if alignment is not None else None,
                    }
                )
            if alignment is None:
                label_completion_windows(rows, args.positive_window)
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    if alignment_method == "monotone_ot":
        print(f"OT worker={args.worker_index} skipped_short={skipped_short} audited={audited}", flush=True)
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
    parser.add_argument(
        "--alignment-method",
        choices=("auto", "budget", "annotations", "monotone_ot"),
        default="auto",
    )
    parser.add_argument("--alignment-audit-output", type=Path)
    parser.add_argument("--audit-episodes", type=int, default=32)
    parser.add_argument("--ot-temperature", type=float, default=0.2)
    parser.add_argument("--ot-duration-weight", type=float, default=0.2)
    parser.add_argument("--ot-action-weight", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    if (
        args.positive_window <= 0
        or args.num_workers <= 0
        or args.audit_episodes < 0
        or args.ot_temperature <= 0
        or args.ot_duration_weight < 0
        or args.ot_action_weight < 0
    ):
        parser.error("positive-window/workers/temp must be positive; weights and audit-episodes must be nonnegative")
    if not 0 <= args.worker_index < args.num_workers:
        parser.error("worker-index must be in [0, num-workers)")
    print(f"wrote {build(args)} examples to {args.output}")


if __name__ == "__main__":
    main()
