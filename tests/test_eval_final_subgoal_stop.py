"""Run the real evaluation loop with fake simulator/model dependencies."""

import ast
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


EVAL_PATH = Path(__file__).resolve().parents[1] / "OpenFly-Platform/train/eval.py"


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    def run(enabled, subgoals=3, timed_out=False, missing_decomposition=False, with_controller=True, goal=100):
        for name in tuple(os.environ):
            if name.startswith(("SUBGOAL_", "OPENFLY_EVAL_", "NAVILA_", "OPENFLY_DECOMPOSITION_")):
                monkeypatch.delenv(name)
        config = tmp_path / "eval.json"
        config.write_text(
            json.dumps(
                [
                    {
                        "image_path": "env_airsim_fake/frame.jpg",
                        "pos": [[0, 0, 0], [goal, 0, 0]],
                        "yaw": [0],
                        "gpt_instruction": "Navigate to the goal",
                    }
                ]
            )
        )
        for name, value in {
            "OPENFLY_EVAL_INFO": str(config),
            "OPENFLY_EVAL_LOG_DIR": str(tmp_path),
            "OPENFLY_EVAL_RESULTS_PATH": str(tmp_path / "samples.jsonl"),
            "OPENFLY_EVAL_SUMMARY_PATH": str(tmp_path / "summary.json"),
            "NAVILA_MODEL_PATH": str(tmp_path / "checkpoint"),
            "NAVILA_ENABLE_IGKS": "0",
            "OPENFLY_DECOMPOSITION_ROOT": str(tmp_path),
        }.items():
            monkeypatch.setenv(name, value)
        if enabled is not None:
            monkeypatch.setenv("SUBGOAL_STOP_ON_FINAL_ENTRY", str(int(enabled)))
        if with_controller:
            monkeypatch.setenv("SUBGOAL_COMPLETION_CHECKPOINT", "fake-classifier.pt")

        decomposition = SimpleNamespace(
            subgoals=[
                SimpleNamespace(id=str(index), action="go", landmark=f"landmark {index}", max_steps=5)
                for index in range(subgoals)
            ]
        )
        if missing_decomposition:
            decomposition = None
        outcomes = iter([False] + [True] * subgoals)
        controller = SimpleNamespace(
            reset=Mock(),
            observe=Mock(
                side_effect=lambda **kwargs: SimpleNamespace(
                    confirmed=(complete := next(outcomes)) and not timed_out,
                    timed_out=complete and timed_out,
                    probability=0.9 if complete else 0.1,
                )
            ),
        )
        bridge = SimpleNamespace(
            set_camera_pose=Mock(),
            get_camera_data=Mock(return_value=object()),
            print_info=Mock(),
            pass_len=0.0,
            distance_to_goal=[],
            success=[],
            osr=[],
            spl=[],
        )
        policy = SimpleNamespace(get_action_head=lambda: object(), config=SimpleNamespace(enable_igks=False))
        builder = SimpleNamespace(load_pretrained_model=lambda *args, **kwargs: (None, policy, None, None))
        monkeypatch.setitem(sys.modules, "llava.model.builder", builder)
        get_action = Mock(return_value=0 if missing_decomposition else 1)
        namespace = dict(
            os=os,
            json=json,
            math=math,
            sys=sys,
            Path=Path,
            traceback=traceback,
            REPOSITORY_ROOT=tmp_path,
            time=SimpleNamespace(strftime=time.strftime, sleep=lambda seconds: None),
            atexit=SimpleNamespace(register=lambda callback: None, unregister=lambda callback: None),
            np=SimpleNamespace(rad2deg=math.degrees),
            cv2=SimpleNamespace(imwrite=lambda *args: True),
            Image=SimpleNamespace(fromarray=lambda image: SimpleNamespace(convert=lambda mode: object())),
            SubgoalCompletionClassifier=SimpleNamespace(load_checkpoint=lambda *args, **kwargs: object()),
            LearnedCompletionController=lambda *args, **kwargs: controller,
            SigLIPSubgoalScorer=lambda *args, **kwargs: SimpleNamespace(score=lambda *args: (0.5, 0.2)),
            load_episode_decomposition=lambda *args: decomposition,
            build_subgoal_instruction=lambda *args: "active subgoal",
            AirsimBridge=lambda env: bridge,
            kill_env_process=lambda keyword: None,
            get_action=get_action,
        )
        # Avoid importing AirSim/CUDA libraries while executing production loop
        # and metric functions unchanged, rather than duplicating their behavior.
        names = {"main", "calculate_distance", "calculate_path_length", "calculate_spl", "getPoseAfterMakeAction"}
        tree = ast.parse(EVAL_PATH.read_text())
        module = ast.Module(
            body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names],
            type_ignores=[],
        )
        exec(compile(module, str(EVAL_PATH), "exec"), namespace)
        namespace["main"]()
        sample = json.loads((tmp_path / "samples.jsonl").read_text())
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert not sample["image_error"], sample["error"]
        return sample, summary, controller, get_action

    return run


def test_entry_ablation_stops_before_executing_transition_action(evaluate):
    sample, summary, controller, _ = evaluate(True)
    assert sample["actions"] == [1, 1, 0]
    assert sample["executed_path_length"] == 6
    assert sample["navigation_error"] == 94
    assert sample["success"] == sample["oracle_success"] == sample["spl"] == 0
    assert sample["stopped"] and sample["stopped_on_final_subgoal_entry"]
    assert not sample["hierarchical_finished"]
    assert len(sample["completed_subgoals"]) == 2
    assert sample["final_subgoal_index"] == 2
    assert controller.observe.call_count == 3
    assert summary["stop_on_final_subgoal_entry"] and summary["final_subgoal_entry_stops"] == 1


@pytest.mark.parametrize("enabled", [False, None])
def test_default_policy_executes_final_subgoal_and_waits_for_completion(evaluate, enabled):
    sample, summary, controller, _ = evaluate(enabled)
    assert sample["actions"] == [1, 1, 1, 0]
    assert sample["executed_path_length"] == 9
    assert sample["hierarchical_finished"]
    assert len(sample["completed_subgoals"]) == 3
    assert not sample["stopped_on_final_subgoal_entry"]
    assert controller.observe.call_count == 4
    assert summary["final_subgoal_entry_stops"] == 0


@pytest.mark.parametrize("goal, expected_success", [(100, 0), (10, 1)])
def test_single_subgoal_stops_at_start_but_metrics_use_actual_position(evaluate, goal, expected_success):
    sample, summary, controller, get_action = evaluate(True, subgoals=1, goal=goal)
    assert sample["actions"] == [0]
    assert sample["executed_path_length"] == 0
    assert sample["navigation_error"] == goal
    assert sample["success"] == sample["oracle_success"] == expected_success
    assert sample["spl"] == expected_success
    assert not sample["completed_subgoals"] and not sample["hierarchical_finished"]
    controller.observe.assert_not_called()
    get_action.assert_not_called()
    assert summary["final_subgoal_entry_stops"] == 1


def test_timeout_transition_also_triggers_final_entry_stop(evaluate):
    sample, _, _, _ = evaluate(True, timed_out=True)
    assert sample["stopped_on_final_subgoal_entry"]
    assert sample["actions"] == [1, 1, 0]


def test_missing_decomposition_retains_normal_model_stop(evaluate):
    sample, summary, _, _ = evaluate(True, missing_decomposition=True)
    assert sample["actions"] == [0] and sample["stopped"]
    assert not sample["stopped_on_final_subgoal_entry"]
    assert summary["final_subgoal_entry_stops"] == 0


def test_final_entry_mode_requires_completion_controller(evaluate):
    with pytest.raises(ValueError, match="requires SUBGOAL_COMPLETION_CHECKPOINT"):
        evaluate(True, with_controller=False)
