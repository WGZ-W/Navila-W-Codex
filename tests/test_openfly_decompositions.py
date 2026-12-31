import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.navigation.generate_openfly_decompositions import (
    Episode,
    cached_result,
    finish_episode,
    parse_response,
    verify_all,
    write_json,
)


def response(*actions):
    subgoals = [
        {
            "id": index,
            "action": action,
            "landmark": "small blue and white octagonal two-story building",
            "landmark_type": "object",
            "termination": f"finish {action}",
            "max_steps": 5,
        }
        for index, action in enumerate(actions, 1)
    ]
    return json.dumps({"subgoals": subgoals})


def test_verify_phase_is_rejected_and_retried():
    episode = Episode("24620", "Fly directly to the blue and white octagonal building.", 2)
    generate = Mock(return_value=[response("fly straight")])
    result = finish_episode(episode, response("fly straight", "verify"), {}, generate, 2)

    assert [item.action for item in result.subgoals] == ["fly straight"]
    assert "Fold its landmark details" in generate.call_args.args[0][0]


def test_semantic_stages_can_be_valid_but_ot_ineligible(tmp_path):
    episode = Episode("1", "Rise, turn left, then fly straight to the building.", 2)
    backend = {"prompt_version": "openfly-v2"}
    answer = response("rise", "turn left", "fly straight")
    generate = Mock(return_value=[answer])
    result = finish_episode(episode, answer, backend, generate, 2)
    write_json(tmp_path / "1.json", asdict(result))

    assert len(result.subgoals) == 3
    assert "2 recorded steps" in generate.call_args.args[0][0]
    assert verify_all(tmp_path, [episode], backend) == 0
    report = json.loads((tmp_path / "coverage.json").read_text())
    assert report["valid"] == 1 and report["ot_eligible"] == 0
    assert report["ot_ineligible"] == [{"episode_id": "1", "steps": 2, "subgoals": 3}]
    with pytest.raises(ValueError, match="settings differ"):
        cached_result(tmp_path / "1.json", episode, {"prompt_version": "v1"})


def test_requires_integer_consecutive_ids():
    episode = Episode("1", "Fly straight to the building.", 2)
    answer = json.loads(response("fly straight"))
    answer["subgoals"][0]["id"] = 2
    with pytest.raises(ValueError, match="consecutive integer IDs"):
        parse_response(json.dumps(answer), episode, {})


def test_launcher_passes_worker_arguments_without_extra_tokens(tmp_path):
    root = Path(__file__).resolve().parents[1]
    manifest = tmp_path / "train manifest.jsonl"
    dataset_info = tmp_path / "dataset_info.json"
    manifest.touch()
    dataset_info.touch()
    (tmp_path / "config.json").touch()
    interpreter = tmp_path / "mock-python"
    interpreter.write_text(
        '#!/bin/bash\nprintf "gpu=%s\\n" "$CUDA_VISIBLE_DEVICES"\nprintf "%s\\n" "$@"\n'
    )
    interpreter.chmod(0o755)
    logs = tmp_path / "logs"
    env = dict(
        os.environ,
        QWEN_PYTHON=str(interpreter),
        QWEN_MODEL_PATH=str(tmp_path),
        QWEN_GPUS="1,3",
        OPENFLY_DECOMPOSITION_MANIFEST=str(manifest),
        OPENFLY_RLDS_DATASET_INFO=str(dataset_info),
        OPENFLY_DECOMPOSITION_OUTPUT=str(tmp_path / "output"),
        OPENFLY_DECOMPOSITION_LOG_ROOT=str(logs),
    )
    result = subprocess.run(
        ["bash", str(root / "scripts/navigation/generate_openfly_decompositions.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for index, gpu in enumerate((1, 3)):
        (log,) = logs.glob(f"*/worker-{index}.log")
        argv = log.read_text().splitlines()
        assert argv[0] == f"gpu={gpu}"
        assert argv[-4:] == ["--num-workers", "2", "--worker-index", str(index)]
        assert argv[argv.index("--manifest") + 1] == str(manifest)
        assert "+" not in argv
    assert "--check-only" in result.stdout.splitlines()
