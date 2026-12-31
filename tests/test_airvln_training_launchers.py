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
        target.write_text(
            f'#!/bin/bash\nprintf "tool={name} complete=%s collected=%s\\n" "$AIRVLN_REQUIRE_COMPLETE_DATA" "$AIRVLN_REQUIRE_COLLECTED_DATA"\nprintf "%s\\n" "$@"\n'
        )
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
            "CUDA_VISIBLE_DEVICES",
            "TRAIN_BUDGET_MODE",
            "NUM_TRAIN_EPOCHS",
            "WARMUP_STEPS",
            "WARMUP_RATIO",
            "NONFINITE_CHECK_MODE",
            "GRADIENT_CHECKPOINTING",
            "DATALOADER_NUM_WORKERS",
            "HISTORY_OUTPUT_GRID_SIZE",
        ):
            env.pop(key)
    env.update(PATH=f"{binary}:{env['PATH']}", OUTPUT_DIR=str(tmp_path / "output"))
    return env


def launch(env, *options, formal=False):
    script = "airvln_full_instruction_formal.sh" if formal else "airvln_full_instruction.sh"
    return subprocess.run(
        ["bash", str(ROOT / "scripts/train" / script), *options],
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
    assert result.returncode != 0 and "ALLOW_AUTO_RESUME=1" in result.stdout
    environment["ALLOW_AUTO_RESUME"] = "1"
    assert launch(environment).returncode == 0


def test_invalid_mode_fails_before_launch(environment):
    environment["TRAIN_MODE"] = "full"
    result = launch(environment)
    assert result.returncode != 0 and "TRAIN_MODE must be lora or frozen" in result.stdout


@pytest.mark.parametrize("devices,workers", [("0", 1), ("1,2,3", 3), ("GPU-abcdef,GPU-123456", 2)])
def test_default_worker_count_follows_visible_devices(environment, devices, workers):
    environment["CUDA_VISIBLE_DEVICES"] = devices
    result = launch(environment)
    assert result.returncode == 0, result.stdout
    assert f"--nproc_per_node={workers}" in result.stdout


def test_inherited_four_worker_count_is_rejected_and_logged_before_preflight(environment):
    environment.update(CUDA_VISIBLE_DEVICES="0", GPUS_PER_NODE="4")
    result = launch(environment)
    assert result.returncode != 0
    assert "GPUS_PER_NODE=4 exceeds 1 visible GPU(s)" in result.stdout
    assert "tool=python" not in result.stdout and "tool=torchrun" not in result.stdout
    logs = list((Path(environment["OUTPUT_DIR"]) / "logs").glob("train-*.log"))
    assert len(logs) == 1
    assert "CUDA_VISIBLE_DEVICES=0" in logs[0].read_text()
    assert "GPUS_PER_NODE=4 exceeds 1 visible GPU(s)" in logs[0].read_text()


@pytest.mark.parametrize("devices", ["", "-1", "0,0", "0,", ",0", "0,,1", "0, 1", "0,invalid"])
def test_invalid_device_selection_fails_before_preflight(environment, devices):
    environment["CUDA_VISIBLE_DEVICES"] = devices
    result = launch(environment)
    assert result.returncode != 0 and "CUDA_VISIBLE_DEVICES must list distinct" in result.stdout
    assert "tool=python" not in result.stdout and "tool=torchrun" not in result.stdout


def test_data_preflight_errors_are_logged_and_block_training(environment):
    binary = Path(environment["PATH"].split(os.pathsep)[0]) / "python"
    binary.write_text('#!/bin/bash\necho "test preflight failure" >&2\nexit 7\n')
    result = launch(environment)
    assert result.returncode == 7
    assert "tool=torchrun" not in result.stdout
    logs = list((Path(environment["OUTPUT_DIR"]) / "logs").glob("train-*.log"))
    assert "test preflight failure" in logs[0].read_text()


def test_formal_profile_uses_collected_snapshot_and_full_epochs(environment):
    environment["AIRVLN_REQUIRE_COMPLETE_DATA"] = "1"
    result = launch(environment, formal=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "tool=python complete=0 collected=1" in result.stdout
    assert "--max_steps\n-1" in result.stdout and "--num_train_epochs\n3" in result.stdout
    assert "--nproc_per_node=3" in result.stdout and "--lora_enable\nTrue" in result.stdout
    assert "--save_steps\n1000" in result.stdout and "--save_total_limit\n0" in result.stdout
    assert "--nonfinite_check_mode\nstep" in result.stdout
    assert "--warmup_steps\n200" in result.stdout and "--warmup_ratio\n0" in result.stdout


def test_formal_profile_rejects_inherited_smoke_budget(environment):
    environment["MAX_STEPS"] = "200"
    result = launch(environment, formal=True)
    assert result.returncode != 0 and "Complete epochs" in result.stderr
    assert "tool=torchrun" not in result.stdout


def test_formal_step_budget_and_performance_overrides(environment):
    environment.update(
        TRAIN_BUDGET_MODE="steps",
        MAX_STEPS="500",
        WARMUP_STEPS="20",
        NONFINITE_CHECK_MODE="strict",
        DATALOADER_NUM_WORKERS="2",
        GRADIENT_CHECKPOINTING="False",
    )
    result = launch(environment, formal=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for setting in (
        "--max_steps\n500",
        "--warmup_steps\n20",
        "--nonfinite_check_mode\nstrict",
        "--dataloader_num_workers\n2",
        "--gradient_checkpointing\nFalse",
    ):
        assert setting in result.stdout


def test_history_pooling_is_explicit_and_default_inherits_checkpoint(environment):
    result = launch(environment)
    assert result.returncode == 0 and "--history_output_grid_size" not in result.stdout
    environment["HISTORY_OUTPUT_GRID_SIZE"] = "6"
    result = launch(environment)
    assert result.returncode == 0 and "--history_output_grid_size\n6" in result.stdout
    environment["HISTORY_OUTPUT_GRID_SIZE"] = "-1"
    result = launch(environment)
    assert result.returncode != 0 and "HISTORY_OUTPUT_GRID_SIZE must be" in result.stdout


def test_grid6_profile_preserves_full_training_and_checkpoint_policy(environment):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/train/airvln_history_grid6_3gpu.sh")],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for setting in (
        "checkpoint-32000",
        "--nproc_per_node=3",
        "--history_output_grid_size\n6",
        "--num_train_epochs\n3",
        "--max_steps\n-1",
        "--lora_enable\nTrue",
        "--per_device_train_batch_size\n1",
        "--gradient_accumulation_steps\n8",
        "--warmup_steps\n200",
        "--save_steps\n1000",
        "--eval_steps\n1000",
        "--save_total_limit\n0",
    ):
        assert setting in result.stdout
    assert "tool=python complete=0 collected=1" in result.stdout


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"TRAIN_BUDGET_MODE": "typo"}, "TRAIN_BUDGET_MODE must be"),
        ({"TRAIN_BUDGET_MODE": "steps", "MAX_STEPS": "-1"}, "positive integer MAX_STEPS"),
        ({"TRAIN_BUDGET_MODE": "steps", "MAX_STEPS": "200"}, "smaller than the step budget"),
        ({"WARMUP_STEPS": "bad"}, "WARMUP_STEPS must be"),
    ],
)
def test_formal_invalid_budgets_fail_before_preflight(environment, overrides, message):
    environment.update(overrides)
    result = launch(environment, formal=True)
    assert result.returncode != 0 and message in result.stderr
    assert "tool=python" not in result.stdout and "tool=torchrun" not in result.stdout


def test_formal_data_preparation_wrapper_logs_and_stays_cache_only(environment, tmp_path):
    environment["AIRVLN_PREPARE_LOG_DIR"] = str(tmp_path / "prepare_logs")
    environment["AIRVLN_PREPARED_ROOT"] = str(tmp_path / "full_data")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/navigation/prepare_airvln_full_training.sh")],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for option in ("--collected-only", "--allow-partial", "--episode-cache-root"):
        assert option in result.stdout
    assert "--collect-missing" not in result.stdout and "--require-complete" not in result.stdout
    assert str(tmp_path / "full_data") in result.stdout
    logs = list((tmp_path / "prepare_logs").glob("*.log"))
    assert len(logs) == 1 and "--collected-only" in logs[0].read_text()


def test_aerialvln_s_training_profile_uses_prepared_manifests_and_formal_lora(environment, tmp_path):
    prepared = tmp_path / "aerialvln-s"
    old_output = tmp_path / "openfly-output"
    s_output = tmp_path / "s-output"
    environment.update(
        AIRVLN_PREPARED_ROOT=str(prepared),
        CUDA_VISIBLE_DEVICES="1,2,3",
        GPUS_PER_NODE="4",
        OUTPUT_DIR=str(old_output),
        AERIALVLN_S_OUTPUT_DIR=str(s_output),
    )
    launcher = ROOT / "scripts/train/aerialvln_s_full_instruction.sh"

    def start():
        return subprocess.run(["bash", str(launcher)], env=environment, capture_output=True, text=True)

    result = start()
    assert result.returncode != 0
    assert "AIRVLN_DATASET=aerialvln-s" in result.stderr
    assert "tool=torchrun" not in result.stdout

    prepared.mkdir()
    for name in ("train.json", "dev.json"):
        (prepared / name).write_text("{}\n")
    df = tmp_path / "bin" / "df"
    df.write_text('#!/bin/bash\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted on\\n"\n'
                  'printf "disk 100000000 10 %s 1%% /data\\n" "$TEST_FREE_KIB"\n')
    df.chmod(0o755)
    environment.update(TEST_FREE_KIB="0", AERIALVLN_S_MIN_FREE_GIB="2")
    result = start()
    assert result.returncode != 0
    assert "Insufficient checkpoint space" in result.stderr and "Available: 0 MiB" in result.stderr
    assert not s_output.exists()
    assert "tool=torchrun" not in result.stdout

    environment["TEST_FREE_KIB"] = "2097152"
    result = start()
    assert result.returncode == 0, result.stdout + result.stderr
    for setting in (
        f"Train manifest: {prepared / 'train.json'}",
        f"dev manifest: {prepared / 'dev.json'}",
        f"--output_dir\n{s_output}",
        "tool=python complete=0 collected=1",
        "--nproc_per_node=3",
        "--navigation_action_space\nairvln",
        "--num_actions\n8",
        "--lora_enable\nTrue",
        "--history_output_grid_size\n6",
    ):
        assert setting in result.stdout
    assert not old_output.exists()
    assert list((s_output / "logs").glob("train-*.log"))
