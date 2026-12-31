"""Exercise failure isolation and recovery without models, RPCs or GPUs."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from llava.navigation.airvln_observations import (
    AirVLNEnvironmentError,
    AirVLNObservationError,
    ObservationDiagnostics,
    inspect_frame,
)
from llava.navigation.airvln_progress import (
    COMPATIBLE_KEYS,
    EvaluationProgress,
    checkpoint_digest,
    json_digest,
    load_completed,
)


def tasks():
    return [
        {"episode_id": str(index), "scene_id": 10, "instruction": {"instruction_text": f"task {index}"}}
        for index in range(3)
    ]


def result(episode):
    return {
        "episode_id": episode["episode_id"],
        "scene_id": episode["scene_id"],
        "instruction": episode["instruction"]["instruction_text"],
        "success": 1,
        "oracle_success": 1,
        "distance_to_goal": 2,
        "ndtw": 0.9,
        "sdtw": 0.9,
        "path_length": 5,
        "native_steps": 2,
        "stop_reason": "model_stop",
    }


def test_simulator_retry_rebuilds_environment_and_counts_episode_once(tmp_path):
    factory = Mock(side_effect=lambda: SimpleNamespace(close=Mock()))
    progress = EvaluationProgress(tmp_path, {}, tasks())

    def evaluate(env, episode, attempt):
        if episode["episode_id"] == "0" and attempt == 1:
            raise AirVLNObservationError("black frame", {"last_action": 5})
        return result(episode)

    progress.run(factory, evaluate)
    assert factory.call_count == 2
    assert len(progress.records) == 3 and progress.attempt_errors == 1
    assert progress.summary()["status"] == "complete"
    failures = [json.loads(line) for line in (tmp_path / "failures.jsonl").read_text().splitlines()]
    assert len(failures) == 1 and not failures[0]["retry_exhausted"]
    assert failures[0]["details"]["last_action"] == 5


def test_exhausted_error_continues_next_episode_without_inflating_coverage(tmp_path):
    progress = EvaluationProgress(tmp_path, {}, tasks())

    def evaluate(env, episode, attempt):
        if episode["episode_id"] == "0":
            raise AirVLNObservationError("unavailable")
        return result(episode)

    progress.run(lambda: SimpleNamespace(close=lambda: None), evaluate, retries=1)
    summary = progress.save_summary()
    assert summary["status"] == "partial" and summary["failed_episode_ids"] == ["0"]
    assert summary["evaluated_episodes"] == 2 and summary["pending_episodes"] == 1
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["success_rate"] == 1 and summary["success_rate_over_expected"] == pytest.approx(2 / 3)
    assert summary["metrics_scope"] == "completed_episodes" and summary["attempt_errors"] == 2


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), ValueError("policy shape"), KeyboardInterrupt()])
def test_policy_errors_and_interruptions_do_not_retry_or_discard_completed_results(tmp_path, error):
    env = SimpleNamespace(close=Mock())
    factory = Mock(return_value=env)
    progress = EvaluationProgress(tmp_path, {}, tasks())

    def evaluate(env, episode, attempt):
        if episode["episode_id"] == "1":
            raise error
        return result(episode)

    with pytest.raises(type(error)):
        progress.run(factory, evaluate)
    assert factory.call_count == 1 and env.close.call_count == 1
    assert progress.completed == {"0"}
    assert json.loads((tmp_path / "summary.json").read_text())["evaluated_episodes"] == 1


def test_consecutive_infrastructure_failures_are_bounded(tmp_path):
    factory = Mock(side_effect=AirVLNObservationError("server unavailable"))
    progress = EvaluationProgress(tmp_path, {}, tasks())
    with pytest.raises(AirVLNEnvironmentError, match="2 consecutive"):
        progress.run(factory, lambda *args: None, retries=1, max_consecutive_errors=2)
    assert factory.call_count == 4 and progress.failed == ["0", "1"]


def test_default_continues_after_multiple_consecutive_bad_episodes(tmp_path):
    episodes = tasks() + [{"episode_id": "3", "scene_id": 11, "instruction": {"instruction_text": "task 3"}}]
    progress = EvaluationProgress(tmp_path, {}, episodes)

    def evaluate(env, episode, attempt):
        if episode["episode_id"] in ("0", "1"):
            raise AirVLNObservationError("invalid image")
        row = result(episode)
        if episode["episode_id"] == "2":
            row["distance_to_goal"] = float("nan")
        return row

    progress.run(lambda: SimpleNamespace(close=lambda: None), evaluate, retries=0)
    summary = progress.summary()
    assert summary["failed_episode_ids"] == ["0", "1", "2"]
    assert summary["evaluated_episodes"] == 1
    assert summary["attempted_episodes"] == 4 and summary["unattempted_episodes"] == 0
    assert summary["success_rate_over_expected"] == 0.25


@pytest.fixture
def previous_run(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"num_actions":8}')
    (checkpoint / "adapter_model.safetensors").write_bytes(b"tiny weights")
    metadata = {key: None for key in COMPATIBLE_KEYS}
    metadata.update(checkpoint=str(checkpoint), instruction_mode="full", split="val_seen", episodes=-1)
    (source / "config.json").write_text(json.dumps(metadata))
    (source / "samples.jsonl").write_text(json.dumps(result(tasks()[0])) + '\n{"episode_id":')
    current = {**metadata, "checkpoint_sha256": checkpoint_digest(checkpoint), "episodes_sha256": json_digest(tasks())}
    return source, metadata, current


def test_legacy_resume_ignores_truncated_last_write_and_preserves_original(previous_run, tmp_path):
    source, _, current = previous_run
    original = (source / "samples.jsonl").read_bytes()
    records = load_completed(source, current, tasks())
    target = tmp_path / "new"
    target.mkdir()
    progress = EvaluationProgress(target, current, tasks(), records)
    seen = []

    def evaluate(env, episode, attempt):
        seen.append(episode["episode_id"])
        return result(episode)

    progress.run(lambda: SimpleNamespace(close=lambda: None), evaluate)
    assert seen == ["1", "2"] and progress.summary()["resumed_episodes"] == 1
    assert progress.summary()["status"] == "complete"
    assert (source / "samples.jsonl").read_bytes() == original


@pytest.mark.parametrize(
    "field,value", [("split", "val_unseen"), ("max_steps", 900), ("history_mode", "none"), ("seed", 42)]
)
def test_resume_rejects_changed_protocol(previous_run, field, value):
    source, _, current = previous_run
    current[field] = value
    with pytest.raises(ValueError, match=field):
        load_completed(source, current, tasks())


def test_resume_verifies_relocated_weights_and_rejects_changed_contents(previous_run, tmp_path):
    source, _, current = previous_run
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    original = Path(current["checkpoint"])
    for path in original.iterdir():
        (relocated / path.name).write_bytes(path.read_bytes())
    current["checkpoint"] = str(relocated)
    assert len(load_completed(source, current, tasks())) == 1
    (relocated / "adapter_model.safetensors").write_bytes(b"different weights")
    current["checkpoint_sha256"] = checkpoint_digest(relocated)
    with pytest.raises(ValueError, match="checkpoint contents"):
        load_completed(source, current, tasks())


def test_new_resume_rejects_dataset_mutation_even_when_ids_unchanged(previous_run):
    source, metadata, current = previous_run
    metadata.update(episodes_sha256=current["episodes_sha256"], checkpoint_sha256=current["checkpoint_sha256"])
    (source / "config.json").write_text(json.dumps(metadata))
    modified = tasks()
    modified[1]["reference_path"] = [[999, 0, 0]]
    current["episodes_sha256"] = json_digest(modified)
    with pytest.raises(ValueError, match="episodes_sha256"):
        load_completed(source, current, modified)


@pytest.mark.parametrize("kind", ["duplicate", "corrupt", "nonfinite"])
def test_resume_rejects_invalid_completed_records(previous_run, kind):
    source, _, current = previous_run
    row = result(tasks()[0])
    text = json.dumps(row) + "\n"
    if kind == "duplicate":
        text *= 2
    elif kind == "corrupt":
        text += "broken json\n"
    else:
        row["ndtw"] = float("nan")
        text = json.dumps(row) + "\n"
    (source / "samples.jsonl").write_text(text)
    with pytest.raises(ValueError):
        load_completed(source, current, tasks())


def test_invalid_sensor_snapshots_have_a_run_wide_bound(tmp_path):
    import numpy as np

    recorder = ObservationDiagnostics(tmp_path, max_snapshots=1)
    for _ in range(3):
        _, _, details = inspect_frame(np.zeros((2, 2, 3), dtype=np.uint8), np.full((2, 2), float("nan")))
        recorder.record(details, np.zeros((2, 2, 3), dtype=np.uint8))
    assert len(list((tmp_path / "observation_errors").glob("*.npz"))) == 1
    assert len((tmp_path / "observation_errors.jsonl").read_text().splitlines()) == 3


def test_cli_resumes_completed_tasks_and_saves_partial_metrics_on_simulator_error(tmp_path, monkeypatch):
    from llava.model import builder
    from llava.navigation import airvln, airvln_environment

    script = Path(__file__).resolve().parents[1] / "scripts/navigation/eval_airvln.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = runpy.run_path(str(script))
    main = namespace["main"]
    main.__globals__["preflight"] = lambda args: tasks()
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(history_num_frames=4)
    model.get_action_head = lambda: model
    loader = Mock(return_value=(None, model, None, None))
    monkeypatch.setattr(builder, "load_pretrained_model", loader)
    monkeypatch.setattr(
        airvln_environment, "create_environment", lambda *args, **kwargs: SimpleNamespace(close=lambda: None)
    )

    def evaluate(env, policy, controller, scorer, selector, episode, decomposition, **kwargs):
        if episode["episode_id"] == "1":
            raise AirVLNObservationError("missing frame")
        return result(episode)

    monkeypatch.setattr(airvln, "evaluate_episode", evaluate)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"navigation_history":"recent"}')
    output = tmp_path / "first"
    base_argv = [str(script), "--checkpoint", str(checkpoint), "--instruction-mode", "full", "--episode-retries", "0"]
    monkeypatch.setattr(sys, "argv", [*base_argv, "--output-dir", str(output)])
    assert main() == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["evaluated_episodes"] == 2 and summary["failed_episode_ids"] == ["1"]
    monkeypatch.setattr(airvln, "evaluate_episode", lambda *args, **kwargs: result(args[5]))
    resumed = tmp_path / "resumed"
    monkeypatch.setattr(sys, "argv", [*base_argv, "--resume-from", str(output), "--output-dir", str(resumed)])
    assert main() == 0
    summary = json.loads((resumed / "summary.json").read_text())
    assert summary["resumed_episodes"] == 2 and summary["evaluated_episodes"] == 3
    assert len((resumed / "samples.jsonl").read_text().splitlines()) == 3
