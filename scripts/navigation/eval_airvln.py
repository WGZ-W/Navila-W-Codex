#!/usr/bin/env python3
"""Evaluate a frozen NaVILA checkpoint with native AirVLN actions and metrics."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/mnt/sdd/weiguanzhao/AirVLN_ws"))
    parser.add_argument("--airvln-root", type=Path, default=ROOT / "AirVLN")
    parser.add_argument("--dataset", choices=["aerialvln", "aerialvln-s"], default="aerialvln")
    parser.add_argument("--split", choices=["train", "val_seen", "val_unseen", "test"], default="val_unseen")
    parser.add_argument("--episodes", type=int, default=-1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/navila-openfly-action-head-offline-fp32-restart/checkpoint-7600",
    )
    parser.add_argument("--decompositions", type=Path)
    parser.add_argument("--completion-checkpoint", type=Path, default=ROOT / "checkpoints/subgoal_completion/best.pt")
    parser.add_argument("--completion-method", choices=["temporal_gru", "dillm_mfd"], default="temporal_gru")
    parser.add_argument("--instruction-mode", choices=["subgoals", "full"], default="subgoals")
    parser.add_argument("--device", default=os.environ.get("NAVILA_EVAL_DEVICE", "cuda:0"))
    parser.add_argument("--completion-device", default=os.environ.get("SUBGOAL_COMPLETION_DEVICE", "cpu"))
    parser.add_argument("--scorer-device", default=os.environ.get("SUBGOAL_SIGLIP_DEVICE", "cpu"))
    parser.add_argument("--igks-device", default=os.environ.get("IGKS_DEVICE", "cpu"))
    parser.add_argument("--disable-igks", action="store_true")
    parser.add_argument("--max-steps", type=int, default=500, help="Native primitive budget per episode")
    parser.add_argument("--max-decisions", type=int, default=500)
    parser.add_argument(
        "--max-stalled-stops",
        type=int,
        default=3,
        help="End a hierarchical episode after this many consecutive held STOPs",
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--confirmation-frames", type=int, default=2)
    parser.add_argument("--min-steps", type=int, default=3)
    parser.add_argument("--rgb-order", choices=["auto", "RGB", "BGR"], default="auto")
    parser.add_argument("--history-mode", choices=["auto", "recent", "igks", "none"], default="auto")
    parser.add_argument("--frame-timeout", type=float, default=10.0)
    parser.add_argument("--episode-retries", type=int, default=1, help="Scene rebuild/retries after simulator errors")
    parser.add_argument(
        "--max-consecutive-episode-errors", type=int, default=0,
        help="Stop after this many consecutive failed episodes; 0 continues through all selected episodes",
    )
    parser.add_argument(
        "--max-error-snapshots", type=int, default=16, help="Run-wide cap on saved invalid sensor arrays"
    )
    parser.add_argument(
        "--resume-from", type=Path, help="Import completed episodes from an earlier run into a new output"
    )
    parser.add_argument(
        "--debug-images", action="store_true", help="Save actual vision/history inputs and bounded image comparisons"
    )
    parser.add_argument(
        "--debug-max-frames", type=int, default=16, help="Per-episode cap on saved frames and decisions"
    )
    parser.add_argument(
        "--stop-on-final-entry", action="store_true", help="Optional early-stop ablation; disabled by default"
    )
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, help="New output directory, never overwrite an earlier run")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs/dependencies without loading models or contacting simulators",
    )
    args = parser.parse_args()
    if (
        args.max_steps <= 0
        or args.max_decisions <= 0
        or args.max_stalled_stops <= 0
        or args.debug_max_frames <= 0
        or args.episodes == 0
        or args.episodes < -1
        or args.episode_retries < 0
        or args.max_consecutive_episode_errors < 0
        or args.max_error_snapshots < 0
    ):
        parser.error("Budgets must be positive; episodes must be -1 or positive")
    if args.instruction_mode == "full" and args.stop_on_final_entry:
        parser.error("--stop-on-final-entry requires --instruction-mode subgoals")
    if (
        not 0 <= args.threshold <= 1
        or args.confirmation_frames <= 0
        or args.min_steps <= 0
        or not 1 <= args.port <= 65535
    ):
        parser.error("Invalid completion thresholds/durations or simulator port")
    for name in ("workspace", "airvln_root", "checkpoint", "completion_checkpoint"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if (args.checkpoint / "config.json").is_file():
        checkpoint_config = json.loads((args.checkpoint / "config.json").read_text())
    else:
        checkpoint_config = {}
    if args.rgb_order == "auto":
        args.rgb_order = checkpoint_config.get("navigation_rgb_order", "RGB")
    if args.history_mode == "auto":
        args.history_mode = checkpoint_config.get("navigation_history", "igks")
    if args.disable_igks:
        args.history_mode = "none"
    if not math.isfinite(args.frame_timeout) or args.frame_timeout < 0:
        parser.error("frame-timeout must be finite and nonnegative")
    args.decompositions = (
        (args.decompositions or ROOT / "data/airvln/decompositions" / args.split).expanduser().resolve()
    )
    if args.resume_from is not None:
        args.resume_from = args.resume_from.expanduser().resolve()
        if args.output_dir is not None and args.output_dir.expanduser().resolve() == args.resume_from:
            parser.error("--resume-from and --output-dir must differ; preserve the original run")
    return args


def preflight(args):
    from llava.navigation.airvln import episode_decomposition, read_episodes

    episodes = read_episodes(args.workspace, args.split, args.episodes, dataset=args.dataset)
    errors = []
    required = [args.checkpoint / "config.json", args.airvln_root / "src/vlnce_src/env.py"]
    if getattr(args, "resume_from", None) is not None:
        required += [args.resume_from / "config.json", args.resume_from / "samples.jsonl"]
    if args.instruction_mode == "subgoals":
        required.append(args.completion_checkpoint)
    for path in required:
        if not path.is_file():
            errors.append(f"Missing file: {path}")
    for scene in sorted({int(item["scene_id"]) for item in episodes}):
        folder = args.workspace / "ENVs" / f"env_{scene}"
        if not any(folder.rglob("AirVLN.sh")):
            errors.append(f"Scene launcher not found below {folder}")
    invalid = []
    for episode in episodes if args.instruction_mode == "subgoals" else []:
        try:
            episode_decomposition(args.decompositions, episode)
        except (OSError, ValueError, TypeError) as error:
            invalid.append(f"{episode['episode_id']}: {error}")
    if invalid:
        errors.append(
            f"Invalid/missing decompositions: {len(invalid)}/{len(episodes)}; examples: " + "; ".join(invalid[:2])
        )
    dependencies = ["airsim", "msgpackrpc", "gym", "lmdb", "msgpack_numpy", "fastdtw", "numba", "igraph", "yacs", "cv2"]
    scorer_path = Path(
        os.environ.get("SUBGOAL_SIGLIP_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224")
    )
    if args.instruction_mode == "subgoals" and not scorer_path.is_dir():
        errors.append(f"Missing completion similarity model: {scorer_path}")
    if args.history_mode == "igks":
        dependencies += ["spacy", "ultralytics"]
        for name, default in (
            ("IGKS_BERT_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert"),
            ("IGKS_NOUN_CLASSIFIER_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert/bert_scene_object_classifier.pt"),
            ("IGKS_SIGLIP_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224"),
            ("IGKS_DETECTOR_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt"),
        ):
            path = Path(os.environ.get(name, default))
            if not path.exists():
                errors.append(f"Missing {name}: {path}")
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        errors.append("Missing runtime modules (see requirements-airvln-eval.txt): " + ", ".join(missing))
    report = {
        "workspace": str(args.workspace),
        "split": args.split,
        "episodes": len(episodes),
        "checkpoint": str(args.checkpoint),
        "decompositions": str(args.decompositions),
        "instruction_mode": args.instruction_mode,
        "action_protocol": "AirVLN native 0..7; 8=(1,1), 9=(1,1,1)",
        "success_protocol": "terminated and XY Euclidean distance <= 20",
        "errors": errors,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if errors:
        raise ValueError("Preflight failed; fix the listed inputs/dependencies before evaluation")
    return episodes


def main():
    args = arguments()
    try:
        episodes = preflight(args)
    except (OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1
    if args.check_only:
        return 0

    import random
    import numpy as np
    import torch
    from llava.igks import IGKSConfig, IGKSSelector
    from llava.model.builder import load_pretrained_model
    from llava.navigation import DillmStyleMFDClassifier, LearnedCompletionController, SubgoalCompletionClassifier
    from llava.navigation.airvln import RecentHistorySelector, episode_decomposition, evaluate_episode
    from llava.navigation.airvln_environment import create_environment
    from llava.navigation.airvln_observations import ObservationDiagnostics
    from llava.navigation.airvln_progress import EvaluationProgress, checkpoint_digest, json_digest, load_completed
    from llava.navigation.image_diagnostics import ImageInputRecorder
    from llava.navigation.subgoal_scorer import SigLIPSubgoalScorer

    metadata = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    metadata.update(
        action_protocol="native AirVLN; long forward expands to 2/3 primitives",
        success_protocol="terminated and horizontal distance <= 20",
        weights_updated=False,
        completion_clock="elapsed native primitives; one observation per executed state/subgoal",
    )
    try:
        metadata["episodes_sha256"] = json_digest(episodes)
        metadata["checkpoint_sha256"] = checkpoint_digest(args.checkpoint)
        metadata["model_resources"] = {
            name: os.environ[name]
            for name in sorted(os.environ)
            if name.startswith(("IGKS_", "SUBGOAL_")) and name.endswith(("PATH", "MODEL"))
        }
        if args.instruction_mode == "subgoals":
            metadata["completion_sha256"] = hashlib.sha256(args.completion_checkpoint.read_bytes()).hexdigest()
            metadata["decompositions_sha256"] = json_digest(
                [
                    json.loads((args.decompositions / f"{episode['episode_id']}.json").read_text())
                    for episode in episodes
                ]
            )
        records = load_completed(args.resume_from, metadata, episodes) if args.resume_from else []
        if args.output_dir is not None:
            output = args.output_dir.expanduser().resolve()
            output.mkdir(parents=True, exist_ok=False)
        else:
            parent = Path(os.environ.get("AIRVLN_OUTPUT_ROOT", ROOT / "logs/airvln")).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(
                tempfile.mkdtemp(prefix=f"{args.checkpoint.name}-{time.strftime('%Y%m%d-%H%M%S')}-", dir=parent)
            )
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        progress = EvaluationProgress(output, metadata, episodes, records)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Evaluation recovery/output setup failed: {error}", file=sys.stderr, flush=True)
        return 1
    print(f"Evaluation output: {output}", flush=True)
    print(f"Completed episodes restored: {len(records)}; pending: {len(episodes) - len(records)}", flush=True)
    if len(records) == len(episodes):
        print(json.dumps(progress.save_summary(), indent=2), flush=True)
        return 0
    diagnostics = ImageInputRecorder(output / "debug_images", args.debug_max_frames) if args.debug_images else None
    observation_diagnostics = ObservationDiagnostics(output, args.max_error_snapshots)
    if diagnostics is not None:
        print(f"Image diagnostics: {output / 'debug_images'}", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    failure = None
    try:
        _, policy, _, _ = load_pretrained_model(
            str(args.checkpoint), args.checkpoint.name, device=args.device, device_map={"": args.device}
        )
        policy.eval().requires_grad_(False)
        if policy.get_action_head() is None:
            raise ValueError("NaVILA checkpoint has no action classifier")
        controller = scorer = None
        if args.instruction_mode == "subgoals":
            classifier_type = (
                SubgoalCompletionClassifier if args.completion_method == "temporal_gru" else DillmStyleMFDClassifier
            )
            classifier = classifier_type.load_checkpoint(args.completion_checkpoint, device=args.completion_device)
            classifier.eval().requires_grad_(False)
            controller = LearnedCompletionController(
                classifier,
                threshold=args.threshold,
                confirmation_frames=args.confirmation_frames,
                min_steps=args.min_steps,
            )
            scorer_path = os.environ.get(
                "SUBGOAL_SIGLIP_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224"
            )
            scorer = SigLIPSubgoalScorer(scorer_path, device=args.scorer_device)
        selector = None
        if args.history_mode == "recent":
            selector = RecentHistorySelector(int(getattr(policy.config, "history_num_frames", 4)))
        elif args.history_mode == "igks":
            config = IGKSConfig(
                capacity=int(getattr(policy.config, "history_num_frames", 4)),
                threshold_scale=float(getattr(policy.config, "igks_threshold_scale", 0.5)),
                redundancy_threshold=float(getattr(policy.config, "igks_redundancy_threshold", 0.9)),
                device=args.igks_device,
            )
            for field, variable in (
                ("bert_model_path", "IGKS_BERT_MODEL_PATH"),
                ("noun_classifier_path", "IGKS_NOUN_CLASSIFIER_PATH"),
                ("siglip_model_path", "IGKS_SIGLIP_MODEL_PATH"),
                ("detector_model_path", "IGKS_DETECTOR_MODEL_PATH"),
                ("spacy_model", "IGKS_SPACY_MODEL"),
            ):
                if variable in os.environ:
                    setattr(config, field, os.environ[variable])
            selector = IGKSSelector(config)

        def environment_factory():
            return create_environment(
                args.airvln_root,
                args.workspace,
                output,
                args.split,
                args.max_steps,
                args.port,
                frame_timeout=args.frame_timeout,
                observation_diagnostics=observation_diagnostics,
            )

        with (output / "steps.jsonl").open("w", encoding="utf-8") as events:

            def evaluate_task(environment, episode, attempt):
                def on_event(event):
                    events.write(
                        json.dumps({"episode_id": str(episode["episode_id"]), "attempt": attempt, **event}) + "\n"
                    )
                    events.flush()

                recorder = diagnostics
                if recorder is not None and attempt > 1:
                    recorder = ImageInputRecorder(
                        output / "debug_images" / f"retry-{attempt - 1}", args.debug_max_frames
                    )
                return evaluate_episode(
                    environment,
                    policy,
                    controller,
                    scorer,
                    selector,
                    episode,
                    (
                        episode_decomposition(args.decompositions, episode)
                        if args.instruction_mode == "subgoals"
                        else None
                    ),
                    max_steps=args.max_steps,
                    max_decisions=args.max_decisions,
                    max_stalled_stops=args.max_stalled_stops,
                    rgb_order=args.rgb_order,
                    stop_on_final_entry=args.stop_on_final_entry,
                    on_event=on_event,
                    diagnostics=recorder,
                )

            progress.run(
                environment_factory,
                evaluate_task,
                retries=args.episode_retries,
                max_consecutive_errors=args.max_consecutive_episode_errors,
            )
    except KeyboardInterrupt:
        failure = "Interrupted"
    except Exception:
        failure = traceback.format_exc()
        print(failure, file=sys.stderr, flush=True)
    finally:
        try:
            summary = progress.save_summary(failure)
        except OSError as error:
            summary = progress.summary(failure)
            summary["status"] = "partial"
            summary["error"] = f"{failure or ''}\nFailed to save summary: {error}".strip()
            print(summary["error"], file=sys.stderr, flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
