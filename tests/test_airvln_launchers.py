"""Check command forwarding and private server directories without running Python."""

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher_env(tmp_path):
    fake = tmp_path / "bin/python"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/bash\nprintf "cwd=%s\\n" "$PWD"\nprintf "gpu=%s device=%s\\n" "$CUDA_VISIBLE_DEVICES" "$NAVILA_EVAL_DEVICE"\n'
        'printf "%s\\n" "$@"\n'
    )
    fake.chmod(0o755)
    env = dict(os.environ)
    for name in tuple(env):
        if name.startswith(("AIRVLN_", "AERIALVLN_", "NAVILA_", "SUBGOAL_", "IGKS_")) or name == "CUDA_VISIBLE_DEVICES":
            env.pop(name)
    env.update(
        PATH=f"{fake.parent}:{os.environ['PATH']}",
        AIRVLN_WORKSPACE=str(tmp_path / "external workspace"),
        AIRVLN_CONSOLE_LOG_DIR=str(tmp_path / "console"),
        AIRVLN_RUNTIME_PARENT=str(tmp_path / "runtime"),
    )
    return env


def test_eval_launcher_selects_7600_and_forwards_smoke_test_options(launcher_env):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/navigation/eval_airvln_7600.sh"), "--check-only", "--episodes", "1"],
        env=launcher_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "checkpoint-7600" in result.stdout
    assert "--episodes\n1" in result.stdout and "--check-only" in result.stdout
    assert "--port\n31000" in result.stdout


def test_aerialvln_s_eval_uses_physical_gpu_two_and_native_baseline(launcher_env):
    launcher_env.update(CUDA_VISIBLE_DEVICES="0", NAVILA_EVAL_DEVICE="cuda:2")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/navigation/eval_aerialvln_s.sh"), "--episodes", "5"],
        env=launcher_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for option in (
        "gpu=2 device=cuda:0",
        "checkpoint-92000",
        "--dataset\naerialvln-s",
        "--split\nval_seen",
        "--instruction-mode\nfull",
        "--history-mode\nrecent",
        "--max-steps\n500",
        "--episodes\n5",
    ):
        assert option in result.stdout


def test_server_uses_private_runtime_and_external_scenes(launcher_env):
    external = Path(launcher_env["AIRVLN_WORKSPACE"])
    (external / "ENVs").mkdir(parents=True)
    launcher_env.update(AIRVLN_SIM_PORT="32000", AIRVLN_SIM_GPUS="2")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/navigation/start_airvln_server.sh")],
        env=launcher_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--gpus\n2\n--port\n32000" in result.stdout
    runtimes = list(Path(launcher_env["AIRVLN_RUNTIME_PARENT"]).glob("server-*"))
    assert len(runtimes) == 1
    assert (runtimes[0] / "ENVs").resolve() == external / "ENVs"
    assert f"cwd={runtimes[0] / 'AirVLN'}" in result.stdout
    assert (runtimes[0] / "server.log").is_file()


def test_server_fails_before_launch_if_scenes_are_missing(launcher_env):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/navigation/start_airvln_server.sh")],
        env=launcher_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "Missing AirVLN scene directory" in result.stderr
