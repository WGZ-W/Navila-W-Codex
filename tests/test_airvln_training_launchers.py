"""Verify launch arguments without starting Python, CUDA or distributed workers."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def environment(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    for name in ("python", "torchrun"):
        target = binary / name
        target.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        target.chmod(0o755)
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("AIRVLN_", "OPENFLY_", "LORA_")) or key in (
            "ALLOW_AUTO_RESUME",
            "TRAIN_MODE",
            "GPUS_PER_NODE",
            "MAX_STEPS",
            "SAVE_STEPS",
            "SAVE_TOTAL_LIMIT",
        ):
            env.pop(key)
    env.update(PATH=f"{binary}:{env['PATH']}", OUTPUT_DIR=str(tmp_path / "output"))
    return env


def launch(env, *options):
    return subprocess.run(
        ["bash", str(ROOT / "scripts/train/airvln_full_instruction.sh"), *options],
        env=env,
        capture_output=True,
        text=True,
    )


def test_native_baseline_launches_three_workers_and_forwards_overrides(environment):
    environment.update(CUDA_VISIBLE_DEVICES="1,2,3", GPUS_PER_NODE="3", MAX_STEPS="200", SAVE_STEPS="100")
    result = launch(environment, "--seed", "100")
    assert result.returncode == 0, result.stderr
    for option in (
        "--nproc_per_node=3",
        "--navigation_action_space\nairvln",
        "--num_actions\n8",
        "--navigation_history\nrecent",
        "--enable_igks\nFalse",
        "--lora_enable\nTrue",
        "--save_total_limit\n0",
        "--max_steps\n200",
        "--save_steps\n100",
        "--seed\n100",
    ):
        assert option in result.stdout
    assert list((Path(environment["OUTPUT_DIR"]) / "logs").glob("train-*.log"))


def test_frozen_mode_and_existing_run_guard(environment):
    environment["TRAIN_MODE"] = "frozen"
    result = launch(environment)
    assert result.returncode == 0 and "--lora_enable\nFalse" in result.stdout
    (Path(environment["OUTPUT_DIR"]) / "checkpoint-100").mkdir()
    result = launch(environment)
    assert result.returncode != 0 and "ALLOW_AUTO_RESUME=1" in result.stderr
    environment["ALLOW_AUTO_RESUME"] = "1"
    assert launch(environment).returncode == 0


def test_invalid_mode_fails_before_launch(environment):
    environment["TRAIN_MODE"] = "full"
    result = launch(environment)
    assert result.returncode != 0 and "TRAIN_MODE must be lora or frozen" in result.stderr
