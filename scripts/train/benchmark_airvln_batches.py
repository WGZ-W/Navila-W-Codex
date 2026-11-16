#!/usr/bin/env python3
"""Compare AirVLN microbatches or history pooling in isolated short training runs."""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check_devices(devices):
    rows = csv.reader(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True
        ).splitlines()
    )
    available = {row[0].strip(): (int(row[1]), int(row[2])) for row in rows}
    for device in devices:
        if device not in available or available[device][0] > 1024 or available[device][1] > 5:
            raise RuntimeError(
                f"GPU {device} is unavailable/busy: {available.get(device)}; no existing job will be stopped"
            )
    return available


def case_environment(base, checkpoint, output, devices, steps, batch, accumulation, history_grid=None):
    env = dict(base)
    # Avoid inherited training/resource settings silently changing the comparison.
    for key in list(env):
        if key.startswith(("AIRVLN_", "OPENFLY_", "LORA_")):
            env.pop(key)
    env.pop("HISTORY_OUTPUT_GRID_SIZE", None)
    if history_grid is not None:
        env["HISTORY_OUTPUT_GRID_SIZE"] = str(history_grid)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(devices),
        GPUS_PER_NODE=str(len(devices)),
        MODEL_PATH=str(checkpoint),
        OUTPUT_DIR=str(output),
        ALLOW_AUTO_RESUME="0",
        TRAIN_MODE="lora",
        TRAIN_BUDGET_MODE="steps",
        AIRVLN_FORMAL_TRAINING="1",
        AIRVLN_REQUIRE_COLLECTED_DATA="1",
        AIRVLN_REQUIRE_COMPLETE_DATA="0",
        MAX_STEPS=str(steps),
        NUM_TRAIN_EPOCHS="3",
        PER_DEVICE_TRAIN_BATCH_SIZE=str(batch),
        GRADIENT_ACCUMULATION_STEPS=str(accumulation),
        LORA_R="16",
        LORA_ALPHA="32",
        LEARNING_RATE="1e-5",
        WARMUP_STEPS="0",
        WARMUP_RATIO="0",
        GRADIENT_CHECKPOINTING="True",
        NONFINITE_CHECK_MODE="step",
        DATALOADER_NUM_WORKERS="0",
        LOGGING_STEPS="1",
        TRAIN_PROBE_SAMPLES="0",
        MASTER_PORT="29631",
        OPENFLY_MEMORY_LOG_DIR=str(output / "memory"),
        OPENFLY_MEMORY_LOG_STEPS="1",
        OPENFLY_MEMORY_LOG_INTERVAL="30",
        OPENFLY_BENCHMARK_SYNC="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return env


def read_steps(output):
    ranks = {}
    for path in (Path(output) / "memory").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A background process may still be writing its final line.
            if row.get("stage") == "train_step_end":
                ranks.setdefault(str(row["rank"]), {})[row["global_step"]] = row
    return ranks


def summarize(output, steps, warmup, workers, batch, accumulation, returncode):
    ranks = read_steps(output)
    report = {
        "status": "failed",
        "returncode": returncode,
        "output": str(output),
        "workers": workers,
        "batch_per_device": batch,
        "accumulation": accumulation,
        "global_batch": workers * batch * accumulation,
        "warmup_updates": warmup,
        "measured_updates": steps - warmup,
    }
    if returncode != 0 or set(ranks) != {str(i) for i in range(workers)}:
        return report
    durations, per_step = [], []
    for rows in ranks.values():
        if any(i not in rows for i in range(warmup, steps + 1)):
            return report
        durations.append(rows[steps]["elapsed_seconds"] - rows[warmup]["elapsed_seconds"])
    for i in range(warmup + 1, steps + 1):
        per_step.append(max(rows[i]["elapsed_seconds"] - rows[i - 1]["elapsed_seconds"] for rows in ranks.values()))
    elapsed = max(durations)
    report.update(
        status="complete",
        measured_seconds=elapsed,
        seconds_per_update=elapsed / (steps - warmup),
        median_seconds_per_update=statistics.median(per_step),
        samples_per_second=report["global_batch"] * (steps - warmup) / elapsed,
        process_peak_allocated_gib=max(
            row["gpu_peak_allocated_bytes"] for rows in ranks.values() for row in rows.values()
        )
        / 2**30,
        process_peak_reserved_gib=max(
            row["gpu_peak_reserved_bytes"] for rows in ranks.values() for row in rows.values()
        )
        / 2**30,
    )
    return report


def run_case(checkpoint, output, devices, steps, warmup, batch, accumulation, timeout, seed, history_grid=None):
    check_devices(devices)
    output.mkdir(parents=True, exist_ok=False)
    env = case_environment(os.environ, checkpoint, output, devices, steps, batch, accumulation, history_grid)
    command = [
        "bash",
        str(ROOT / "scripts/train/airvln_full_instruction.sh"),
        "--do_eval",
        "False",
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "no",
        "--seed",
        str(seed),
        "--data_seed",
        str(seed),
    ]
    (output / "benchmark_config.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "devices": devices,
                "steps": steps,
                "warmup": warmup,
                "batch": batch,
                "accumulation": accumulation,
                "seed": seed,
                "history_output_grid_size": history_grid,
                "command": command,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Starting batch={batch}, accumulation={accumulation}; log={output / 'console.log'}", flush=True)
    started = time.monotonic()
    last_step = -1
    with (output / "console.log").open("w") as console:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f"Benchmark case exceeded {timeout} seconds")
                rows = read_steps(output).get("0", {})
                step = max(rows, default=0)
                if step != last_step and (step % 5 == 0 or step == steps):
                    print(f"batch={batch}: update {step}/{steps}, wall={time.monotonic() - started:.0f}s", flush=True)
                    last_step = step
                time.sleep(1)
        except BaseException:
            # Only terminate the process group created for this benchmark case.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
    report = summarize(output, steps, warmup, len(devices), batch, accumulation, process.returncode)
    saved_config = output / "config.json"
    config = json.loads((saved_config if saved_config.is_file() else checkpoint / "config.json").read_text())
    grid = (
        config.get("history_output_grid_size", 0)
        if report["status"] == "complete" or history_grid is None
        else history_grid
    )
    effective_grid = grid or config.get("history_image_size", 384) // config.get("history_patch_size", 32)
    report.update(
        history_output_grid_size=grid,
        history_frames=config.get("history_num_frames", 4),
        max_history_tokens=config.get("history_num_frames", 4) * effective_grid**2,
    )
    (output / "benchmark_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory; source checkpoints are read only")
    parser.add_argument("--devices", default="0", help="Idle numeric GPU indices, e.g. 0 or 1,2,3")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10, help="Timing warmup, separate from LR warmup")
    parser.add_argument("--case-timeout", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--comparison", choices=["batch", "history"], default="batch")
    parser.add_argument("--history-grid-size", type=int, default=6, help="Pooled grid in a history comparison")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if any(not device.isdigit() for device in devices) or len(set(devices)) != len(devices):
        parser.error("devices must be distinct numeric indices")
    if not 1 <= args.warmup < args.steps or args.case_timeout <= 0:
        parser.error("Require 1 <= warmup < steps and a positive timeout")
    checkpoint = args.checkpoint.expanduser().resolve()
    required = (
        "config.json",
        "openfly_lora.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "non_lora_trainables.bin",
    )
    if any(not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0 for name in required):
        parser.error("Require a complete local AirVLN LoRA checkpoint")
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("num_actions") != 8:
        parser.error("Require an AirVLN native8 checkpoint")
    input_grid = config.get("history_image_size", 384) // config.get("history_patch_size", 32)
    if args.comparison == "history" and not 1 <= args.history_grid_size < input_grid:
        parser.error(f"Require history-grid-size from 1 to {input_grid - 1}")
    check_devices(devices)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    failure = None
    try:
        cases = (
            [("batch1-accum8", 1, 8, None), ("batch2-accum4", 2, 4, None)]
            if args.comparison == "batch"
            else [("history-full", 1, 8, 0), (f"history-grid{args.history_grid_size}", 1, 8, args.history_grid_size)]
        )
        for name, batch, accumulation, history_grid in cases:
            reports.append(
                run_case(
                    checkpoint,
                    output / name,
                    devices,
                    args.steps,
                    args.warmup,
                    batch,
                    accumulation,
                    args.case_timeout,
                    args.seed,
                    history_grid,
                )
            )
            if reports[-1]["status"] != "complete":
                failure = "Case failed; inspect its console.log (including possible CUDA OOM)"
                break
            time.sleep(3)  # Let the driver's utilization window settle before the next idle-device check.
    except (Exception, KeyboardInterrupt) as error:
        failure = str(error) or "Interrupted"
    summary = {
        "checkpoint": str(checkpoint),
        "devices": devices,
        "comparison": args.comparison,
        "cases": reports,
        "error": failure,
    }
    if len(reports) == 2 and all(report["status"] == "complete" for report in reports):
        summary["batch2_speedup" if args.comparison == "batch" else "history_pool_speedup"] = (
            reports[0]["seconds_per_update"] / reports[1]["seconds_per_update"]
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
