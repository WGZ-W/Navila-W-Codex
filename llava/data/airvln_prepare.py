"""Validate native AirVLN annotations and build leakage-free compact manifests."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

AIRVLN_DATASETS = ("aerialvln", "aerialvln-s")


def validate_dataset_name(dataset):
    if dataset not in AIRVLN_DATASETS:
        raise ValueError(f"Unsupported AirVLN dataset {dataset!r}; expected one of {AIRVLN_DATASETS}")
    return dataset


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_train_groups(workspace, *, dataset="aerialvln", allow_partial=False, rejected=None):
    """Validate whole trajectories; optional exclusions never alter action IDs.

    Split leakage and ambiguous/unsafe IDs always fail, even in partial mode.
    The caller supplies ``rejected`` to include annotation exclusions in its
    coverage report alongside missing or malformed RGB trajectories.
    """
    dataset = validate_dataset_name(dataset)
    path = Path(workspace) / "DATA/data" / dataset / "train.json"
    with path.open() as handle:
        episodes = json.load(handle)["episodes"]
    raw_groups = {}
    seen_episodes = set()
    for episode in episodes:
        tid, eid = str(episode["trajectory_id"]), str(episode["episode_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tid) or eid in seen_episodes:
            raise ValueError("Unsafe trajectory ID or duplicate episode ID")
        seen_episodes.add(eid)
        raw_groups.setdefault(tid, []).append(episode)
    # Inspect official validation files only to reject ID leakage, never to build labels.
    # AerialVLN-S reuses some exact routes between train and val_seen with
    # different instructions. Exclude those routes from training so validation
    # does not share a route with the training manifests.
    seen_overlap = set()
    for split in ("val_seen", "val_unseen"):
        with (path.parent / f"{split}.json").open() as handle:
            held_out = json.load(handle)["episodes"]
        overlap = set(raw_groups) & {str(e["trajectory_id"]) for e in held_out}
        if overlap and split == "val_seen" and dataset == "aerialvln-s":
            seen_overlap = overlap
            if rejected is not None:
                rejected.extend(
                    {
                        "trajectory_id": trajectory_id,
                        "episode_ids": [str(row["episode_id"]) for row in raw_groups[trajectory_id]],
                        "stage": "seen_route_overlap",
                        "error": "Excluded because this route also appears in val_seen",
                    }
                    for trajectory_id in sorted(overlap)
                )
            continue
        if overlap:
            raise ValueError(f"train/{split} trajectory overlap; repair source split provenance")
    for trajectory_id in seen_overlap:
        del raw_groups[trajectory_id]
    groups = {}
    for tid, related in raw_groups.items():
        group = None
        try:
            for episode in related:
                eid = str(episode["episode_id"])
                actions = episode["actions"]
                if not actions:
                    raise ValueError(f"Empty actions for {eid}")
                invalid = [
                    (step, action)
                    for step, action in enumerate(actions)
                    if type(action) is not int or not 0 <= action < 8
                ]
                if invalid:
                    raise ValueError(
                        f"Unsupported native action IDs for {eid}: {invalid[:8]}; "
                        "expected integer IDs 0..7. Other action protocols cannot be remapped implicitly."
                    )
                if actions[-1] != 0 or 0 in actions[:-1]:
                    raise ValueError(f"Require a single terminal STOP for {eid}")
                if len(episode["reference_path"]) != len(actions):
                    raise ValueError(
                        f"Action/observation length mismatch for {eid}: "
                        f"actions={len(actions)}, reference_path={len(episode['reference_path'])}"
                    )
                signature = digest(
                    {
                        k: episode[k]
                        for k in ("scene_id", "actions", "reference_path", "start_position", "start_rotation")
                    }
                )
                if group is not None and group["signature"] != signature:
                    raise ValueError(f"Inconsistent annotations sharing trajectory_id={tid}")
                instruction = episode["instruction"]["instruction_text"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError(f"Missing full instruction for {eid}")
                if group is None:
                    group = {"trajectory_id": tid, "signature": signature, "episode": episode, "episodes": []}
                group["episodes"].append({"episode_id": eid, "instruction": instruction})
        except (KeyError, TypeError, ValueError) as error:
            if not allow_partial:
                raise ValueError(f"Invalid annotations for trajectory {tid}: {error}") from error
            if rejected is not None:
                rejected.append(
                    {
                        "trajectory_id": tid,
                        "episode_ids": [str(row["episode_id"]) for row in related],
                        "stage": "annotation",
                        "error": str(error),
                    }
                )
            continue
        groups[tid] = group
    return groups


def validate_rgb(array):
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8 or not array.size:
        raise ValueError(f"Require uint8 HWC RGB, got {array.shape}/{array.dtype}")
    if not array.any():
        raise ValueError("All-black RGB frame")
    return array


def write_manifests(output, records, source_metadata, dev_fraction=0.1, seed=100):
    if not 0 < dev_fraction < 1 or len(records) < 2:
        raise ValueError("Need at least two complete trajectories and 0 < dev_fraction < 1")
    ordered = sorted(records, key=lambda r: digest([seed, r["trajectory_id"]]))
    dev_count = max(1, min(len(ordered) - 1, round(len(ordered) * dev_fraction)))
    partitions = {"dev": ordered[:dev_count], "train": ordered[dev_count:]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    dataset_id = digest(
        {
            "trajectories": sorted((r["trajectory_id"], r["signature"], r["episodes"]) for r in records),
            "source": source_metadata,
        }
    )
    for name, rows in partitions.items():
        counts = Counter()
        for row in rows:
            for action in row["actions"]:
                counts[action] += len(row["episodes"])
        metadata = {
            "schema_version": 1,
            "source_split": "train",
            "partition": name,
            "action_space": "airvln",
            "history": "recent",
            "dataset_id": dataset_id,
            "seed": seed,
            "dev_fraction": dev_fraction,
            **source_metadata,
        }
        target = output / f"{name}.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"metadata": metadata, "trajectories": rows}, ensure_ascii=False) + "\n")
        if target.exists() and target.read_bytes() != temporary.read_bytes():
            temporary.unlink()
            raise ValueError(
                "Prepared manifests would change. Use a new output directory for a different dataset/subset"
            )
        temporary.replace(target)
        report[name] = {
            "trajectories": len(rows),
            "episodes": sum(len(r["episodes"]) for r in rows),
            "steps": sum(counts.values()),
            "action_counts": dict(sorted(counts.items())),
        }
    return report
