"""Exercise launcher configuration without allocating GPUs or loading a model."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def launcher_env(tmp_path):
    executable = tmp_path / "bin" / "torchrun"
    executable.parent.mkdir()
    executable.write_text('#!/bin/bash\nprintf "visible GPUs: %s\\n" "$CUDA_VISIBLE_DEVICES"\nprintf "%s\\n" "$@"\n')
    executable.chmod(0o755)
    data_root = tmp_path / "data"
    (data_root / "vln_history").mkdir(parents=True)
    cache = tmp_path / "cache.jsonl"
    cache.write_text("{}\n")
    output = tmp_path / "output"
    env = dict(os.environ)
    for name in (
        "CUDA_VISIBLE_DEVICES", "GPUS_PER_NODE", "PER_DEVICE_TRAIN_BATCH_SIZE", "GRADIENT_ACCUMULATION_STEPS",
        "TRAIN_MODE", "SAVE_STEPS", "SAVE_TOTAL_LIMIT", "TRAIN_LOG_FILE", "TRAIN_LOG_DIR", "TRAIN_RUN_ID",
        "IGKS_MODE", "MODEL_PATH", "OPENFLY_MEMORY_LOG_DIR",
    ):
        env.pop(name, None)
    env.update(
        PATH=f"{executable.parent}:{os.environ['PATH']}", OPENFLY_RLDS_ROOT=str(data_root),
        IGKS_KEYFRAME_CACHE=str(cache), OUTPUT_DIR=str(output), ALLOW_AUTO_RESUME="0",
    )
    return env


def run_profile(env, *args):
    script = Path(__file__).resolve().parents[1] / "scripts/train/openfly_action_head_3gpu.sh"
    return subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True)


def test_three_gpu_profile_keeps_fresh_lora_and_all_thousand_step_checkpoints(launcher_env):
    result = run_profile(launcher_env)
    assert result.returncode == 0, result.stderr
    for expected in (
        "visible GPUs: 1,2,3", "--nproc_per_node=3", "--per_device_train_batch_size\n1",
        "--gradient_accumulation_steps\n21", "--lora_enable\nTrue", "--igks_mode\noffline",
        "--save_steps\n1000", "--save_total_limit\n0",
        "--model_name_or_path\n/mnt/sdc/weiguanzhao/navila-llama3-8b-8f",
        "auto-resume allowed: 0",
    ):
        assert expected in result.stdout


def test_three_gpu_profile_accepts_overrides_and_forwards_extra_args(launcher_env):
    launcher_env.update(CUDA_VISIBLE_DEVICES="0,2,3", GRADIENT_ACCUMULATION_STEPS="22", SAVE_STEPS="500")
    result = run_profile(launcher_env, "--max_steps", "10")
    assert result.returncode == 0, result.stderr
    assert "visible GPUs: 0,2,3" in result.stdout
    assert "--gradient_accumulation_steps\n22" in result.stdout
    assert "--save_steps\n500" in result.stdout
    assert "--max_steps\n10" in result.stdout


@pytest.mark.parametrize("devices", ["2,3", "1,1,3", "1,2,3,4", "", "-1", "1,2,x"])
def test_three_gpu_profile_rejects_invalid_device_lists(launcher_env, devices):
    launcher_env["CUDA_VISIBLE_DEVICES"] = devices
    result = run_profile(launcher_env)
    assert result.returncode != 0
    assert "three distinct GPU indices" in result.stderr


def test_three_gpu_profile_rejects_worker_count_mismatch(launcher_env):
    launcher_env["GPUS_PER_NODE"] = "2"
    result = run_profile(launcher_env)
    assert result.returncode != 0
    assert "GPUS_PER_NODE must be 3" in result.stderr


def test_three_gpu_profile_does_not_silently_resume_an_old_run(launcher_env):
    (Path(launcher_env["OUTPUT_DIR"]) / "checkpoint-1000").mkdir(parents=True)
    result = run_profile(launcher_env)
    assert result.returncode != 0
    assert "ALLOW_AUTO_RESUME=1" in result.stderr
