#!/usr/bin/env python3
"""Collect expert RGB observations into pickle-backed episode LMDB for NaVILA."""

import argparse
import hashlib
import io
import json
import pickle
import sys
from pathlib import Path

import lmdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

META_KEY = b"__navila_airvln_collection_meta__"
MAP_SIZE = 5_000_000_000_000


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pose_matches_reference(pose, reference):
    pose = np.asarray(pose, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if pose.shape != (7,) or reference.shape != (6,) or not np.isfinite(pose).all():
        return False
    if not np.allclose(pose[:3], reference[:3], atol=0.02, rtol=0):
        return False
    qw, qx, qy, qz = pose[3:7]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    difference = yaw - reference[5]
    return abs(np.arctan2(np.sin(difference), np.cos(difference))) <= 0.002


def load_existing_episode(value, episode):
    from llava.data.airvln_episode_cache import _EpisodeUnpickler, validate_episode

    payload = _EpisodeUnpickler(io.BytesIO(bytes(value))).load()
    validate_episode(payload, episode)
    return payload


def collect_episode(environment, episode, *, scene_retries, progress):
    from llava.data.airvln_episode_cache import validate_episode
    from llava.data.airvln_prepare import validate_rgb
    from llava.navigation.airvln_observations import AirVLNEnvironmentError, AirVLNObservationError

    actions = np.asarray(episode["actions"], dtype=np.int64)
    references = np.asarray(episode["reference_path"], dtype=np.float64)
    for attempt in range(scene_retries + 1):
        images, poses = [], []
        current_step = 0
        try:
            observation, done, _ = environment.reset_episode(episode)
            for step, action in enumerate(actions):
                current_step = step
                if done:
                    raise ValueError("Simulator ended before terminal STOP")
                if not pose_matches_reference(observation.get("pose"), references[step]):
                    raise ValueError("Simulator pose/action alignment mismatch")
                images.append(validate_rgb(observation["rgb"]).copy())
                poses.append(np.asarray(observation["pose"], dtype=np.float64).copy())
                if step + 1 < len(actions):
                    observation, done, _ = environment.step(int(action))

            payload = [
                {"rgb": np.stack(images), "pose": np.stack(poses)},
                np.concatenate((np.zeros(1, dtype=np.int64), actions[:-1])),
                actions,
            ]
            validate_episode(payload, episode)
            return payload, None
        except (AirVLNEnvironmentError, ValueError) as error:
            details = getattr(error, "details", {})
            simulator_unavailable = isinstance(error, AirVLNEnvironmentError) and (
                details.get("stage") in ("scene_startup", "set_pose")
                or details.get("reason") == "no_sensor_response"
            )
            if simulator_unavailable:
                if attempt == scene_retries:
                    print(f"{progress} scene recovery exhausted in scene {episode['scene_id']}: {error}", flush=True)
                    raise
                print(
                    f"{progress} scene {episode['scene_id']} RPC failure: {error}. "
                    f"Reopening scene and retrying from step 0 ({attempt + 1}/{scene_retries}).",
                    flush=True,
                )
                # The next reset opens a fresh scene. Replay from the start
                # because a timed-out pose request may already have applied.
                environment.close()
                continue
            if isinstance(error, AirVLNEnvironmentError) and not isinstance(error, AirVLNObservationError):
                raise
            return None, {
                "trajectory_id": str(episode["trajectory_id"]),
                "episode_id": str(episode["episode_id"]),
                "step": current_step,
                "action": int(actions[current_step]),
                "error_type": type(error).__name__,
                "error": str(error),
                "details": details,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/mnt/sdd/weiguanzhao/AirVLN_ws"))
    parser.add_argument("--airvln-root", type=Path, default=ROOT / "AirVLN")
    parser.add_argument("--dataset", choices=("aerialvln", "aerialvln-s"), default="aerialvln-s")
    parser.add_argument(
        "--output", type=Path, help="Pickle-backed LMDB path; defaults to a dataset-specific train cache"
    )
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--frame-timeout", type=float, default=15.0)
    parser.add_argument(
        "--scene-retries", type=int, default=2, help="Reopen the scene and replay after RPC failure (default: 2)"
    )
    parser.add_argument("--max-trajectories", type=int, help="Collect a deterministic prefix for a smoke run")
    args = parser.parse_args()
    if args.max_trajectories is not None and args.max_trajectories <= 0:
        parser.error("--max-trajectories must be positive")
    if args.frame_timeout <= 0:
        parser.error("--frame-timeout must be positive")
    if args.scene_retries < 0:
        parser.error("--scene-retries must be nonnegative")

    from llava.data.airvln_prepare import digest, read_train_groups

    workspace = args.workspace.expanduser().resolve()
    airvln_root = args.airvln_root.expanduser().resolve()
    annotation_root = workspace / "DATA/data" / args.dataset
    excluded = []
    groups = read_train_groups(workspace, dataset=args.dataset, rejected=excluded)
    selected_ids = sorted(groups)
    if excluded:
        print(
            f"Excluded {len(excluded)} routes that overlap AerialVLN-S val_seen; "
            "they will not be collected for training.",
            flush=True,
        )
    if args.max_trajectories is not None:
        selected_ids = selected_ids[: args.max_trajectories]
    if not selected_ids:
        raise ValueError(f"No training trajectories found for {args.dataset}")

    output = args.output.expanduser().resolve() if args.output else (
        workspace / "DATA/img_features/episode_cache" / args.dataset / "train"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    source_files = {
        name: sha256_file(annotation_root / f"{name}.json")
        for name in ("train", "val_seen", "val_unseen")
    }
    metadata = {
        "schema_version": 1,
        "format": "pickle-lmdb-airvln-episode-v1",
        "dataset_variant": args.dataset,
        "source_split": "train",
        "workspace": str(workspace),
        "source_annotation_sha256": source_files,
        "selected_trajectory_count": len(selected_ids),
        "selected_trajectory_ids_sha256": digest(selected_ids),
        "excluded_seen_overlap_count": len(excluded),
        "excluded_seen_overlap_ids_sha256": digest(sorted(row["trajectory_id"] for row in excluded)),
        "max_trajectories": args.max_trajectories,
        "observation_contract": {
            "rgb": "uint8 HWC, one pre-action frame per labeled step, including terminal STOP",
            "pose": "float WXYZ quaternion, aligned with reference_path",
            "previous_actions": "zero at step 0, then prior annotated action",
            "oracle_actions": "native AirVLN action IDs 0..7, including terminal STOP 0",
            "serialization": "pickle.HIGHEST_PROTOCOL; payload=[observations, previous_actions, oracle_actions]",
        },
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")

    output.mkdir(parents=True, exist_ok=True)
    database = lmdb.open(str(output), map_size=MAP_SIZE, readahead=False, subdir=True, meminit=False)
    environment = None
    try:
        with database.begin(write=True) as transaction:
            existing_metadata = transaction.get(META_KEY)
            if existing_metadata is None:
                if database.stat()["entries"]:
                    raise ValueError(
                        f"Existing LMDB has no NaVILA pickle metadata: {output}; choose a new output path"
                    )
                transaction.put(META_KEY, metadata_bytes, overwrite=False)
            elif bytes(existing_metadata) != metadata_bytes:
                raise ValueError(
                    "Existing cache metadata differs from the requested dataset/selection; choose a new output path"
                )
        (output / "collection_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        max_steps = max(len(groups[trajectory_id]["episode"]["actions"]) for trajectory_id in selected_ids) + 1
        from llava.navigation.airvln_environment import create_environment

        environment = create_environment(
            airvln_root,
            workspace,
            output.parent / f"{output.name}_logs",
            "train",
            max_steps,
            args.port,
            frame_timeout=args.frame_timeout,
            track_metrics=False,
            detect_collisions=False,
            require_depth=False,
        )

        saved = 0
        skipped = 0
        failed = []
        # Preserve the selected IDs and cache signature while reusing each scene.
        scene_order = sorted(selected_ids, key=lambda trajectory_id: int(groups[trajectory_id]["episode"]["scene_id"]))
        for index, trajectory_id in enumerate(scene_order, start=1):
            group = groups[trajectory_id]
            episode = group["episode"]
            key = str(group["episodes"][0]["episode_id"]).encode("utf-8")
            with database.begin(buffers=True) as transaction:
                existing = transaction.get(key)
                if existing is not None:
                    load_existing_episode(existing, episode)
                    skipped += 1
                    print(f"[{index}/{len(selected_ids)}] cached {trajectory_id}", flush=True)
                    continue

            progress = f"[{index}/{len(selected_ids)}] {trajectory_id}"
            payload, failure = collect_episode(
                environment, episode, scene_retries=args.scene_retries, progress=progress
            )
            if failure is not None:
                failed.append(failure)
                print(f"{progress} skipped at step {failure['step']}: {failure['error']}", flush=True)
                continue

            serialized = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            with database.begin(write=True) as transaction:
                if not transaction.put(key, serialized, overwrite=False):
                    raise ValueError(f"Concurrent/duplicate cache entry for episode {key.decode()}")
            saved += 1
            print(
                f"{progress} saved {len(episode['actions'])} RGB frames, "
                f"{len(serialized) / (1024 ** 2):.1f} MiB pickle",
                flush=True,
            )

        count = database.stat()["entries"] - 1
        if count + len(failed) != len(selected_ids):
            raise ValueError(
                f"Cache accounting mismatch: collected={count}, failed={len(failed)}, "
                f"selected={len(selected_ids)}"
            )
        report = {
            **metadata,
            "complete": count == len(selected_ids),
            "collected_trajectories": count,
            "failed_trajectory_count": len(failed),
            "failed_trajectories": failed,
            "saved_this_run": saved,
            "reused": skipped,
        }
        temporary = output / "collection_report.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "collection_report.json")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        try:
            if environment is not None:
                environment.close()
        finally:
            database.close()


if __name__ == "__main__":
    main()
