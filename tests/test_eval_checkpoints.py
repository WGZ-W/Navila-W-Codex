"""Exercise checkpoint sequencing and failure handling without models or AirSim."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/navigation/eval_checkpoints.py"


@pytest.fixture
def batch_setup(tmp_path):
    root = tmp_path / "models"
    for name in ("checkpoint-1000", "checkpoint-200", "checkpoint-3000", "checkpoint-final"):
        checkpoint = root / name
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text("{}")
    launcher = tmp_path / "eval.sh"
    launcher.write_text(f"#!/usr/bin/env bash\nexec {sys.executable!r} {str(tmp_path / 'fake_eval.py')!r}\n")
    (tmp_path / "fake_eval.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "checkpoint = Path(os.environ['NAVILA_MODEL_PATH'])\n"
        "with open(os.environ['CALLS'], 'a') as handle:\n"
        "    handle.write(checkpoint.name + '\\n')\n"
        "mode = os.environ.get('FAIL_MODE') if checkpoint.name == 'checkpoint-1000' else None\n"
        "if mode == 'exit': raise SystemExit(7)\n"
        "if mode == 'interrupt': raise SystemExit(130)\n"
        "if mode == 'missing': raise SystemExit(0)\n"
        "summary = dict(run_id=os.environ['OPENFLY_EVAL_RUN_ID'], model_path=str(checkpoint),\n"
        "    status='partial' if mode == 'partial' else 'complete',\n"
        "    expected_samples=2, evaluated_samples=1 if mode == 'partial' else 2,\n"
        "    image_error_samples=1 if mode == 'image_error' else 0, success_rate=0.5)\n"
        "if mode == 'wrong_model': summary['model_path'] = '/wrong/model'\n"
        "if mode == 'empty': summary.update(expected_samples=0, evaluated_samples=0)\n"
        "if mode == 'invalid_schema': summary = []\n"
        "Path(os.environ['OPENFLY_EVAL_SUMMARY_PATH']).write_text(json.dumps(summary))\n"
        "Path(os.environ['OPENFLY_EVAL_RESULTS_PATH']).write_text('{}\\n')\n"
        "Path(os.environ['OPENFLY_EVAL_LOG_FILE']).write_text('fake eval\\n')\n"
    )
    env = dict(os.environ, CALLS=str(tmp_path / "calls.txt"))
    env.pop("FAIL_MODE", None)
    # Inherited single-run paths must never override batch output isolation.
    env["OPENFLY_EVAL_SUMMARY_PATH"] = str(tmp_path / "should-not-exist.json")
    return root, launcher, tmp_path / "results", env


def run_batch(setup, *args):
    root, launcher, output, env = setup
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--checkpoint-root",
            str(root),
            "--eval-script",
            str(launcher),
            "--output-dir",
            str(output),
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_checkpoints_run_in_numeric_order_with_isolated_outputs(batch_setup):
    result = run_batch(batch_setup)
    assert result.returncode == 0, result.stdout + result.stderr
    _, _, output, env = batch_setup
    assert Path(env["CALLS"]).read_text().splitlines() == ["checkpoint-200", "checkpoint-1000", "checkpoint-3000"]
    summary = json.loads((output / "batch-summary.json").read_text())
    assert [row["step"] for row in summary["results"]] == [200, 1000, 3000]
    assert all(row["status"] == "complete" for row in summary["results"])
    assert not Path(env["OPENFLY_EVAL_SUMMARY_PATH"]).exists()
    assert (output / "checkpoint-200/eval.log").exists()
    assert (output / "checkpoint-1000/samples.jsonl").exists()


@pytest.mark.parametrize(
    "mode", ["exit", "partial", "missing", "image_error", "wrong_model", "empty", "invalid_schema"]
)
def test_failed_or_incomplete_evaluation_stops_batch(batch_setup, mode):
    batch_setup[3]["FAIL_MODE"] = mode
    result = run_batch(batch_setup)
    assert result.returncode == 1
    assert Path(batch_setup[3]["CALLS"]).read_text().splitlines() == ["checkpoint-200", "checkpoint-1000"]
    summary = json.loads((batch_setup[2] / "batch-summary.json").read_text())
    assert summary["results"][-1]["status"] == "failed"


def test_continue_on_error_runs_later_checkpoints_but_reports_failure(batch_setup):
    batch_setup[3]["FAIL_MODE"] = "exit"
    result = run_batch(batch_setup, "--continue-on-error")
    assert result.returncode == 1
    assert Path(batch_setup[3]["CALLS"]).read_text().splitlines()[-1] == "checkpoint-3000"
    summary = json.loads((batch_setup[2] / "batch-summary.json").read_text())
    assert [row["status"] for row in summary["results"]] == ["complete", "failed", "complete"]


def test_interrupt_never_starts_next_checkpoint(batch_setup):
    batch_setup[3]["FAIL_MODE"] = "interrupt"
    result = run_batch(batch_setup, "--continue-on-error")
    assert result.returncode == 130
    assert Path(batch_setup[3]["CALLS"]).read_text().splitlines()[-1] == "checkpoint-1000"


def test_step_range_and_dry_run_do_not_launch_evaluation(batch_setup):
    result = run_batch(batch_setup, "--min-step", "1000", "--max-step", "2000", "--dry-run")
    assert result.returncode == 0
    assert "Selected 1 checkpoints" in result.stdout
    assert not Path(batch_setup[3]["CALLS"]).exists()
    assert not batch_setup[2].exists()


def test_step_range_only_evaluates_selected_checkpoints(batch_setup):
    result = run_batch(batch_setup, "--min-step", "1000", "--max-step", "2000")
    assert result.returncode == 0
    assert Path(batch_setup[3]["CALLS"]).read_text().splitlines() == ["checkpoint-1000"]


def test_batch_refuses_to_overwrite_existing_output(batch_setup):
    batch_setup[2].mkdir()
    result = run_batch(batch_setup)
    assert result.returncode == 1
    assert not Path(batch_setup[3]["CALLS"]).exists()


def test_missing_checkpoint_config_is_reported_before_launch(batch_setup):
    (batch_setup[0] / "checkpoint-200/config.json").unlink()
    result = run_batch(batch_setup)
    assert result.returncode == 1
    assert "Missing checkpoint config" in result.stdout
    assert not Path(batch_setup[3]["CALLS"]).exists()


def test_empty_selection_is_an_error(batch_setup):
    result = run_batch(batch_setup, "--min-step", "4000")
    assert result.returncode == 1
    assert "No checkpoint directories" in result.stdout
