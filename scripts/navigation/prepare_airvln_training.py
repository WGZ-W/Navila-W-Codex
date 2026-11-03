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
    parser.add_argument("--output", type=Path, default=ROOT / "data/airvln/full_instruction")
    parser.add_argument("--rgb-lmdb", type=Path)
    parser.add_argument(
        "--collect", action="store_true", help="Collect missing trajectories via the dedicated simulator service"
    )
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--max-trajectories", type=int, help="Select the first N successfully validated trajectories")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Explicitly permit a reported subset when cache trajectories are missing/invalid",
    )
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--rgb-order", choices=["RGB", "BGR"], default="RGB")
    args = parser.parse_args()
    if args.max_trajectories is not None and args.max_trajectories < 2:
        parser.error("Select at least two trajectories")
    if args.collect and args.rgb_lmdb:
        parser.error("Choose cache export or simulator collection")
    import numpy as np
    from PIL import Image
    from llava.data.airvln_prepare import digest, read_train_groups, validate_rgb, write_manifests

    groups = read_train_groups(args.workspace)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = args.rgb_lmdb or args.workspace / "DATA/img_features/collect/AerialVLN/train_rgb"
    source_metadata = {
        "workspace": str(args.workspace.resolve()),
        "rgb_order": args.rgb_order,
        "frame_source": "simulator" if args.collect else str(source.resolve()),
    }
    records, rejected = [], []
    environment = None
    database = None
    try:
        if args.collect:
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
        else:
            import lmdb

            database = lmdb.open(str(source), readonly=True, lock=False, readahead=False, max_readers=2)
        with database.begin() if database is not None else nullcontext(None) as transaction:
            for tid, group in groups.items():
                if args.max_trajectories is not None and len(records) >= args.max_trajectories:
                    break
                episode = group["episode"]
                actions = episode["actions"]
                folder = output / "frames" / tid
                signature = digest([group["signature"], source_metadata])
                marker = folder / "validated.json"
                try:
                    cached = marker.is_file() and json.loads(marker.read_text()).get("signature") == signature
                    if not cached:
                        if marker.exists():
                            raise ValueError("Export provenance changed; use a new output directory")
                        folder.mkdir(parents=True, exist_ok=True)
                        if environment is not None:
                            observation, done, info = environment.reset_episode(episode)
                        for step, action in enumerate(actions):
                            if transaction is not None:
                                key = f"{tid}_{step}_rgb".encode()
                                value = transaction.get(key)
                                if value is None:
                                    raise ValueError(f"Missing RGB key {key.decode()}")
                                if value.startswith(b"\x80"):
                                    # Only use this importer with the user's trusted local archives.
                                    rgb = pickle.loads(value)
                                else:
                                    import msgpack_numpy

                                    rgb = msgpack_numpy.unpackb(value, raw=False)
                            else:
                                if done:
                                    raise ValueError(f"Expert episode ended before terminal STOP at step {step}")
                                if not np.allclose(
                                    info["trajectory"][-1][:3], episode["reference_path"][step][:3], atol=0.02
                                ):
                                    raise ValueError(f"Expert pose/action alignment mismatch at step {step}")
                                qx, qy, qz, qw = info["trajectory"][-1][3:7]
                                yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                                difference = yaw - episode["reference_path"][step][5]
                                if abs(np.arctan2(np.sin(difference), np.cos(difference))) > 0.002:
                                    raise ValueError(f"Expert heading/action alignment mismatch at step {step}")
                                rgb = observation["rgb"]
                            rgb = validate_rgb(rgb)
                            if args.rgb_order == "BGR":
                                rgb = rgb[:, :, ::-1].copy()
                            Image.fromarray(rgb).save(folder / f"{step:06d}.png")
                            if environment is not None and step + 1 < len(actions):
                                observation, done, info = environment.step(action)
                        marker.write_text(json.dumps({"signature": signature, "num_steps": len(actions)}) + "\n")
                    if any(not (folder / f"{step:06d}.png").is_file() for step in range(len(actions))):
                        raise ValueError("Previously exported trajectory has missing frames")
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
                    print(f"validated {len(records)} trajectories: {tid}, {len(actions)} steps", flush=True)
                except (ValueError, TypeError, EOFError, OSError, pickle.UnpicklingError) as error:
                    rejected.append({"trajectory_id": tid, "error": str(error)})
                    if environment is not None:
                        raise
        coverage = {
            "available_train_trajectories": len(groups),
            "selected_complete_trajectories": len(records),
            "rejected_trajectories": rejected,
            "partial_requested": args.allow_partial,
            "max_trajectories": args.max_trajectories,
            "source": source_metadata,
        }
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
        if rejected and not args.allow_partial:
            raise ValueError(
                "Some trajectories are missing/invalid. See coverage.json; collect them or explicitly use --allow-partial"
            )
        report = write_manifests(output, records, source_metadata, args.dev_fraction, args.seed)
        (output / "statistics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        if environment is not None:
            environment.close()
        if database is not None:
            database.close()


if __name__ == "__main__":
    main()
