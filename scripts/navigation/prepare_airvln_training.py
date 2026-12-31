#!/usr/bin/env python3
"""Export trusted local RGB caches or collect expert frames for AirVLN training."""

import argparse
import json
import pickle
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/mnt/sdd/weiguanzhao/AirVLN_ws"))
    parser.add_argument("--dataset", choices=("aerialvln", "aerialvln-s"), default="aerialvln")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rgb-lmdb", type=Path)
    parser.add_argument(
        "--episode-lmdb", type=Path, action="append", default=[], help="Trusted episode LMDB; repeatable"
    )
    parser.add_argument(
        "--episode-cache-root", type=Path, help="Discover trusted train/train_2/scene_* episode archives"
    )
    parser.add_argument(
        "--collect", action="store_true", help="Collect missing trajectories via the dedicated simulator service"
    )
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--collect-missing", action="store_true", help="Render whole trajectories when caches fail")
    parser.add_argument(
        "--collected-only", action="store_true", help="Scan all collected data; never render new frames"
    )
    parser.add_argument("--require-complete", action="store_true", help="Require all compatible train trajectories")
    parser.add_argument("--max-trajectories", type=int, help="Select the first N successfully validated trajectories")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Explicitly permit a reported subset when annotation or RGB trajectories are incompatible/invalid",
    )
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--rgb-order", choices=["RGB", "BGR"], default="RGB")
    args = parser.parse_args()
    if args.max_trajectories is not None and args.max_trajectories < 2:
        parser.error("Select at least two trajectories")
    episode_mode = bool(args.episode_lmdb or args.episode_cache_root)
    if args.collected_only and (
        args.collect or args.collect_missing or args.require_complete or args.max_trajectories is not None
    ):
        parser.error(
            "--collected-only scans all available caches and cannot collect, require full coverage, or limit trajectories"
        )
    if args.collect and (args.rgb_lmdb or episode_mode or args.collect_missing):
        parser.error("Choose cache export or simulator collection")
    if episode_mode and args.rgb_lmdb:
        parser.error("Choose episode archives or per-step RGB LMDB")
    if args.require_complete and args.max_trajectories is not None:
        parser.error("--require-complete cannot be combined with --max-trajectories")
    import numpy as np
    from PIL import Image
    from llava.data.airvln_prepare import digest, read_train_groups, validate_rgb, write_manifests

    rejected = []
    groups = read_train_groups(
        args.workspace, dataset=args.dataset, allow_partial=args.allow_partial, rejected=rejected
    )
    annotation_rejected = len(rejected)
    if annotation_rejected:
        print(
            f"Excluded {annotation_rejected} trajectories due to split policy or invalid annotations; "
            "details will be in coverage.json",
            flush=True,
        )
    if args.output is None:
        default_name = "full_instruction" if args.dataset == "aerialvln" else "aerialvln_s_full_instruction"
        output = ROOT / "data/airvln" / default_name
    else:
        output = args.output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    collection_name = "AerialVLN" if args.dataset == "aerialvln" else "AerialVLN-S"
    source = args.rgb_lmdb or args.workspace / "DATA/img_features/collect" / collection_name / "train_rgb"
    source_metadata = {
        "workspace": str(args.workspace.resolve()),
        "dataset_variant": args.dataset,
        "rgb_order": args.rgb_order,
        "frame_source": "simulator" if args.collect else str(source.resolve()),
    }
    archive_paths = []
    if episode_mode:
        from llava.data.airvln_episode_cache import episode_archive_paths

        archive_paths = episode_archive_paths(args.episode_cache_root, args.episode_lmdb)
        source_metadata["frame_source"] = "episode_lmdb"
        source_metadata["episode_archives"] = [str(path) for path in archive_paths]
    if args.collect_missing:
        source_metadata["collect_missing"] = True
    records = []
    environment = None
    database = None
    archives = None

    def simulator():
        nonlocal environment
        if environment is None:
            from llava.navigation.airvln_environment import create_environment

            environment = create_environment(
                ROOT / "AirVLN",
                args.workspace.resolve(),
                output,
                "train",
                max(len(g["episode"]["actions"]) for g in groups.values()) + 1,
                args.port,
                frame_timeout=15.0,
                track_metrics=False,
                detect_collisions=False,
            )
        return environment

    def write_coverage(error=None):
        coverage = {
            "available_train_trajectories": len(groups) + annotation_rejected,
            "eligible_annotation_trajectories": len(groups),
            "annotation_rejected_trajectories": annotation_rejected,
            "selected_complete_trajectories": len(records),
            "rejected_trajectories": rejected,
            "partial_requested": args.allow_partial,
            "max_trajectories": args.max_trajectories,
            "source": source_metadata,
            "complete_compatible_train": error is None and len(records) == len(groups),
            "collected_only": args.collected_only,
        }
        if error is not None:
            coverage["error"] = f"{type(error).__name__}: {error}"
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")

    try:
        if episode_mode:
            from llava.data.airvln_episode_cache import EpisodeRGBArchives

            archives = EpisodeRGBArchives(archive_paths)
        elif not args.collect:
            import lmdb

            database = lmdb.open(str(source), readonly=True, lock=False, readahead=False, max_readers=2)
        with database.begin() if database is not None else nullcontext(None) as transaction:
            items = groups.items()
            if args.collect or args.collect_missing:
                items = sorted(items, key=lambda row: int(row[1]["episode"]["scene_id"]))
            for tid, group in items:
                if args.max_trajectories is not None and len(records) >= args.max_trajectories:
                    break
                episode = group["episode"]
                actions = episode["actions"]
                folder = output / "frames" / tid
                signature = digest([group["signature"], source_metadata])
                marker = folder / "validated.json"
                try:
                    saved = json.loads(marker.read_text()) if marker.is_file() else {}
                    matches = saved.get("signature") == signature
                    if args.collected_only and not matches:
                        # Earlier preparation may already have exported valid
                        # cache/rendered frames before stopping. Reuse them if
                        # only the former collect-missing policy has changed.
                        previous = digest([group["signature"], {**source_metadata, "collect_missing": True}])
                        matches = saved.get("signature") == previous and saved.get("origin") in (
                            "episode_lmdb",
                            "rgb_lmdb",
                            "simulator",
                        )
                    cached = matches and all((folder / f"{step:06d}.png").is_file() for step in range(len(actions)))
                    if not cached:
                        if marker.exists() and not matches:
                            raise ValueError("Export provenance changed; use a new output directory")
                        folder.mkdir(parents=True, exist_ok=True)
                        details = {"origin": "simulator" if args.collect else "rgb_lmdb"}

                        def export(use_simulator=False):
                            frames = None
                            if use_simulator:
                                observation, done, info = simulator().reset_episode(episode)
                            elif archives is not None:
                                frames, provenance = archives.read(group)
                                details.update(origin="episode_lmdb", **provenance)
                            for step, action in enumerate(actions):
                                if use_simulator:
                                    if done:
                                        raise ValueError(f"Expert episode ended before terminal STOP at step {step}")
                                    if not np.allclose(
                                        info["trajectory"][-1][:3],
                                        episode["reference_path"][step][:3],
                                        atol=0.02,
                                        rtol=0,
                                    ):
                                        raise ValueError(f"Expert pose/action alignment mismatch at step {step}")
                                    qx, qy, qz, qw = info["trajectory"][-1][3:7]
                                    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                                    difference = yaw - episode["reference_path"][step][5]
                                    if abs(np.arctan2(np.sin(difference), np.cos(difference))) > 0.002:
                                        raise ValueError(f"Expert heading/action alignment mismatch at step {step}")
                                    rgb = observation["rgb"]
                                elif frames is not None:
                                    rgb = frames[step]
                                else:
                                    key = f"{tid}_{step}_rgb".encode()
                                    value = transaction.get(key)
                                    if value is None:
                                        raise ValueError(f"Missing RGB key {key.decode()}")
                                    if value.startswith(b"\x80"):
                                        rgb = pickle.loads(value)  # Trusted local archives only.
                                    else:
                                        import msgpack_numpy

                                        rgb = msgpack_numpy.unpackb(value, raw=False)
                                rgb = validate_rgb(rgb)
                                if args.rgb_order == "BGR":
                                    rgb = rgb[:, :, ::-1].copy()
                                Image.fromarray(rgb).save(folder / f"{step:06d}.png")
                                if use_simulator and step + 1 < len(actions):
                                    observation, done, info = simulator().step(action)

                        try:
                            export(use_simulator=args.collect)
                        except (ValueError, TypeError, EOFError, pickle.UnpicklingError) as error:
                            if args.collect or not args.collect_missing:
                                raise
                            print(f"Rendering missing/invalid trajectory {tid}: {error}", flush=True)
                            details = {"origin": "simulator", "cache_error": str(error)}
                            export(use_simulator=True)
                        saved = {"signature": signature, "num_steps": len(actions), **details}
                        marker.write_text(json.dumps(saved) + "\n")
                    if any(not (folder / f"{step:06d}.png").is_file() for step in range(len(actions))):
                        raise ValueError("Previously exported trajectory has missing frames")
                    if cached and args.collected_only and saved.get("signature") != signature:
                        saved["signature"] = signature
                        marker.write_text(json.dumps(saved) + "\n")
                    records.append(
                        {
                            "trajectory_id": tid,
                            "scene_id": episode["scene_id"],
                            "signature": group["signature"],
                            "frame_dir": str(folder.relative_to(output)),
                            "actions": actions,
                            "episodes": group["episodes"],
                        }
                    )
                    if episode_mode or args.collect_missing or args.require_complete or args.collected_only:
                        records[-1]["frame_origin"] = saved.get("origin", "simulator" if args.collect else "rgb_lmdb")
                    print(f"validated {len(records)} trajectories: {tid}, {len(actions)} steps", flush=True)
                except (ValueError, TypeError, EOFError, OSError, pickle.UnpicklingError) as error:
                    rejected.append({"trajectory_id": tid, "stage": "rgb", "error": str(error)})
                    if args.collect or args.collect_missing:
                        raise
        write_coverage()
        if args.require_complete:
            if len(records) != len(groups):
                raise ValueError(
                    "Incomplete compatible train coverage; see coverage.json. Use --collect-missing to fill gaps."
                )
            source_metadata = {
                **source_metadata,
                "coverage": {
                    "complete": True,
                    "eligible_trajectories": len(groups),
                    "selected_trajectories": len(records),
                    "eligible_ids_sha256": digest(sorted(groups)),
                    "annotation_rejected": annotation_rejected,
                },
            }
        elif args.collected_only:
            source_metadata = {
                **source_metadata,
                "coverage": {
                    "preparation_policy": "collected_only",
                    "complete": len(records) == len(groups),
                    "eligible_trajectories": len(groups),
                    "scanned_eligible_trajectories": len(groups),
                    "selected_trajectories": len(records),
                    "eligible_ids_sha256": digest(sorted(groups)),
                    "selected_ids_sha256": digest(sorted(row["trajectory_id"] for row in records)),
                    "annotation_rejected": annotation_rejected,
                },
            }
        unexpected_rejections = [row for row in rejected if row.get("stage") != "seen_route_overlap"]
        if unexpected_rejections and not args.allow_partial:
            raise ValueError(
                "Some trajectories are missing/invalid. See coverage.json; collect them or explicitly use --allow-partial"
            )
        report = write_manifests(output, records, source_metadata, args.dev_fraction, args.seed)
        (output / "statistics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as error:
        write_coverage(error)
        raise
    finally:
        try:
            if environment is not None:
                environment.close()
        finally:
            if database is not None:
                database.close()
            if archives is not None:
                archives.close()


if __name__ == "__main__":
    main()
