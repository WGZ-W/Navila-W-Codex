#!/usr/bin/env python3
"""Evaluate a snapshot of saved checkpoints sequentially without loading models here."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=REPO_ROOT / "checkpoints/navila-openfly-action-head-offline-lora-gpu123-fresh",
    )
    parser.add_argument("--min-step", type=int, default=0)
    parser.add_argument("--max-step", type=int)
    parser.add_argument("--output-dir", type=Path, help="New batch output directory; must not already exist")
    parser.add_argument(
        "--eval-script", type=Path, default=REPO_ROOT / "scripts/navigation/eval_with_subgoal_completion.sh"
    )
    parser.add_argument("--continue-on-error", action="store_true", help="Record failed evaluations and continue")
    parser.add_argument("--dry-run", action="store_true", help="List selected checkpoints without running evaluation")
    args = parser.parse_args()
    if args.min_step < 0 or (args.max_step is not None and args.max_step < args.min_step):
        parser.error("Require 0 <= min-step <= max-step")
    return args


def find_checkpoints(root, min_step, max_step):
    if not root.is_dir():
        raise ValueError(f"Checkpoint root not found: {root}")
    checkpoints = []
    for path in root.iterdir():
        match = re.fullmatch(r"checkpoint-([0-9]+)", path.name)
        if match and path.is_dir():
            step = int(match[1])
            if step >= min_step and (max_step is None or step <= max_step):
                checkpoints.append((step, path.resolve()))
    if not checkpoints:
        raise ValueError("No checkpoint directories match the requested step range")
    return sorted(checkpoints)


def read_summary(path, checkpoint, run_id):
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise ValueError("Evaluation summary must be a JSON object")
    if summary.get("run_id") != run_id or Path(summary.get("model_path") or "").resolve() != checkpoint:
        raise ValueError("Evaluation summary does not match this checkpoint/run")
    expected = summary.get("expected_samples")
    evaluated = summary.get("evaluated_samples")
    if summary.get("status") != "complete" or not isinstance(expected, int) or expected <= 0 or evaluated != expected:
        raise ValueError(f"Incomplete evaluation: {evaluated}/{expected} samples")
    if summary.get("image_error_samples", 0):
        raise ValueError(f"Evaluation contains {summary['image_error_samples']} image-processing failures")
    return summary


def main():
    args = parse_args()
    root = args.checkpoint_root.expanduser().resolve()
    try:
        checkpoints = find_checkpoints(root, args.min_step, args.max_step)
        eval_script = args.eval_script.expanduser().resolve()
        if not eval_script.is_file():
            raise ValueError(f"Evaluation launcher not found: {eval_script}")
        print(f"Selected {len(checkpoints)} checkpoints (snapshot; new checkpoints are not added):", flush=True)
        for step, checkpoint in checkpoints:
            print(f"  step {step}: {checkpoint}", flush=True)
        if args.dry_run:
            return 0
        if args.output_dir is not None:
            output = args.output_dir.expanduser().resolve()
            output.mkdir(parents=True, exist_ok=False)
        else:
            parent = REPO_ROOT / "logs/eval/checkpoints"
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=parent))
    except (OSError, ValueError) as error:
        print(f"Cannot start batch evaluation: {error}", flush=True)
        return 1

    print(f"Batch results: {output / 'batch-summary.json'}", flush=True)
    batch = {"checkpoint_root": str(root), "selected_steps": [step for step, _ in checkpoints], "results": []}
    for index, (step, checkpoint) in enumerate(checkpoints, start=1):
        run_id = checkpoint.name
        run_dir = output / run_id
        run_dir.mkdir()
        summary_path = run_dir / "summary.json"
        env = dict(os.environ)
        # These defaults work with one visible GPU. The single-evaluation
        # launcher supplies the classifier/model paths and IGKS configuration.
        for name, value in {
            "PYTHONUNBUFFERED": "1",
            "NAVILA_EVAL_DEVICE": "cuda:0",
            "SUBGOAL_COMPLETION_DEVICE": "cpu",
            "SUBGOAL_SIGLIP_DEVICE": "cpu",
            "IGKS_DEVICE": "cpu",
        }.items():
            env.setdefault(name, value)
        # Always override single-run paths so inherited settings cannot make
        # different checkpoints overwrite each other's results.
        env.update(
            NAVILA_MODEL_PATH=str(checkpoint),
            OPENFLY_EVAL_RUN_ID=run_id,
            OPENFLY_EVAL_LOG_DIR=str(run_dir),
            OPENFLY_EVAL_LOG_FILE=str(run_dir / "eval.log"),
            OPENFLY_EVAL_RESULTS_PATH=str(run_dir / "samples.jsonl"),
            OPENFLY_EVAL_SUMMARY_PATH=str(summary_path),
        )
        result = {"step": step, "checkpoint": str(checkpoint), "summary_path": str(summary_path)}
        print(f"\n[{index}/{len(checkpoints)}] Evaluating {checkpoint.name}", flush=True)
        try:
            if not (checkpoint / "config.json").is_file():
                raise ValueError(f"Missing checkpoint config: {checkpoint / 'config.json'}")
            (REPO_ROOT / "OpenFly-Platform/test").mkdir(parents=True, exist_ok=True)
            completed = subprocess.run(["bash", str(eval_script)], cwd=REPO_ROOT, env=env, check=False)
            result["returncode"] = completed.returncode
            if completed.returncode in (130, 143, -2, -15):
                raise KeyboardInterrupt
            if completed.returncode != 0:
                raise ValueError(f"Evaluation process exited with code {completed.returncode}")
            result["metrics"] = read_summary(summary_path, checkpoint, run_id)
            result["status"] = "complete"
        except KeyboardInterrupt:
            result.update(status="interrupted", error="Batch interrupted; no further checkpoints will be evaluated")
        except (OSError, ValueError, TypeError) as error:
            result.update(status="failed", error=str(error))
        batch["results"].append(result)
        (output / "batch-summary.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
        print(f"{checkpoint.name}: {result['status']}", flush=True)
        if result.get("error"):
            print(result["error"], flush=True)
        if result["status"] == "interrupted":
            return 130
        if result["status"] == "failed" and not args.continue_on_error:
            print("Batch stopped. Use --continue-on-error to evaluate later checkpoints after failures.", flush=True)
            return 1
    failed = sum(result["status"] != "complete" for result in batch["results"])
    print(
        f"\nBatch finished: {len(batch['results']) - failed} complete, {failed} failed. Results: {output}", flush=True
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
