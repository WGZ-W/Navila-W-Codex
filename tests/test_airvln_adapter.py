"""Validate AirVLN adaptation without CUDA, simulator processes or large models."""

import ast
import copy
import json
import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from llava.navigation.airvln import (
    episode_decomposition,
    evaluate_episode,
    expand_action,
    image_from_observation,
    read_episodes,
)
from llava.navigation.completion_classifier import LearnedCompletionController
from llava.navigation.schemas import Decomposition, Subgoal, instruction_sha256


def task(episode_id="episode1", scene_id=6):
    return {
        "episode_id": episode_id,
        "trajectory_id": "trajectory1",
        "scene_id": scene_id,
        "instruction": {"instruction_text": "Fly to the red house"},
        "goals": [{"position": [100, 0, 0]}],
        "reference_path": [[0, 0, 0]],
    }


def decomposition(count=1):
    instruction = task()["instruction"]["instruction_text"]
    return Decomposition(
        "episode1",
        instruction,
        instruction_sha256(instruction),
        {"kind": "test"},
        tuple(Subgoal(f"g{i}", "fly to", f"house {i}", "object", "reach house", 20) for i in range(count)),
    )


class Environment:
    def __init__(self, done_after=None):
        self.done_after = done_after
        self.actions = []
        self.position = 0
        self.finished = False

    def observe(self, done=False):
        image = np.full((2, 2, 3), len(self.actions), dtype=np.uint8)
        return (
            {"rgb": image},
            done,
            {"distance_to_goal": 100 - self.position, "success": 0, "oracle_success": 0, "is_collisioned": False},
        )

    def reset_episode(self, episode):
        self.actions = []
        self.position = 0
        return self.observe()

    def step(self, action):
        self.actions.append(action)
        self.position += 5 if action == 1 else 0
        return self.observe(action == 0 or len(self.actions) == self.done_after)

    def finish_episode(self):
        self.finished = True
        return self.observe(True)[2]


class Policy(torch.nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.actions = iter(actions)
        self.calls = []

    def predict_action(self, **kwargs):
        self.calls.append(kwargs)
        assert not torch.is_grad_enabled()
        return next(self.actions)


def controller(*outcomes):
    iterator = iter(outcomes)

    def observe(**kwargs):
        value = next(iterator, "none")
        return SimpleNamespace(confirmed=value == "confirmed", timed_out=value == "timeout", probability=0.8)

    return SimpleNamespace(reset=Mock(), observe=Mock(side_effect=observe))


def run(policy, env=None, completion=None, goals=1, selector=None, **kwargs):
    return evaluate_episode(
        env or Environment(),
        policy,
        completion or controller(),
        SimpleNamespace(score=lambda *args: (0.5, 0.4)),
        selector,
        task(),
        decomposition(goals),
        **kwargs,
    )


@pytest.mark.parametrize("action", range(8))
def test_original_actions_keep_native_ids(action):
    assert expand_action(action) == (action,)


@pytest.mark.parametrize("action,count", [(8, 2), (9, 3)])
def test_long_forward_executes_native_primitives_and_keeps_classifier_action(action, count):
    env, model, completion = Environment(), Policy([action]), controller()
    before = model.weight.detach().clone()
    result = run(model, env, completion, max_steps=count)
    assert env.actions == [1] * count
    assert result["native_steps"] == count
    assert result["policy_actions"] == [action]
    assert result["stop_reason"] == "primitive_limit"
    assert completion.observe.call_args.kwargs["action_id"] == action
    assert torch.equal(model.weight, before) and model.weight.grad is None
    assert model.calls[0]["history_images"] == [] and model.calls[0]["history_valid_mask"] is None


@pytest.mark.parametrize("action", [-1, 10, True, 1.2, "1"])
def test_invalid_actions_are_rejected(action):
    with pytest.raises(ValueError):
        expand_action(action)


def test_long_forward_is_interrupted_by_environment_end():
    env, model = Environment(done_after=1), Policy([9])
    result = run(model, env)
    assert env.actions == [1]
    assert result["native_steps"] == 1 and len(model.calls) == 1


def test_long_forward_cannot_exceed_native_step_budget():
    env = Environment()
    result = run(Policy([9]), env, max_steps=2)
    assert env.actions == [1, 1] and env.finished
    assert result["stop_reason"] == "primitive_limit"


def test_stop_is_guarded_until_final_subgoal_completion():
    env, completion = Environment(), controller("none", "confirmed", "none", "confirmed")
    result = run(Policy([0, 1, 0, 1, 0]), env, completion, goals=2)
    assert env.actions == [1, 1, 0]
    assert result["policy_actions"] == [0, 1, 0, 1, 0]
    assert result["hierarchical_finished"] and result["stop_reason"] == "final_confirmed"
    assert completion.reset.call_count == 2
    assert [call.kwargs["is_final"] for call in completion.observe.call_args_list] == [False, False, True, True]
    assert [call.kwargs["elapsed_steps"] for call in completion.observe.call_args_list] == [0, 1, 0, 1]


def test_repeated_suppressed_stops_are_bounded():
    env = Environment()
    result = run(Policy([0, 0]), env, max_decisions=2)
    assert env.actions == [] and env.finished
    assert result["stop_reason"] == "decision_limit"


def test_existing_timeout_policy_can_stop_final_subgoal():
    result = run(Policy([1, 9]), completion=controller("none", "timeout"))
    assert result["native_actions"] == [1, 0]
    assert result["stop_reason"] == "final_timeout"


def test_early_final_entry_is_opt_in_and_does_not_execute_last_subgoal():
    model = Policy([])
    result = run(model, stop_on_final_entry=True)
    assert not model.calls and result["native_actions"] == [0]
    assert not result["hierarchical_finished"]


def test_igks_sees_intermediate_frames_and_resets_each_episode():
    selector = SimpleNamespace(reset=Mock(), get_memory=Mock(return_value=([], [False] * 4)), update=Mock())
    run(Policy([9]), selector=selector, max_steps=3)
    assert [call.args[1] for call in selector.update.call_args_list] == [0, 1, 2]
    assert selector.reset.call_count == 1
    run(Policy([1]), selector=selector, max_steps=1)
    assert selector.reset.call_count == 2
    assert selector.update.call_args.args[1] == 0


class ConstantClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(10.0))
        self.config = SimpleNamespace(num_actions=10)
        self.calls = 0

    def forward(self, numeric_features, actions, hidden=None):
        self.calls += 1
        return self.anchor.expand(1), None


def test_reported_four_stops_cannot_complete_takeoff_without_execution():
    model = ConstantClassifier()
    completion = LearnedCompletionController(model, min_steps=3, confirmation_frames=2)
    env, policy = Environment(), Policy([0, 0, 0, 0, 9])
    scorer = SimpleNamespace(score=Mock(return_value=(0.5, 0.4)))
    events = []
    result = evaluate_episode(env, policy, completion, scorer, None, task(), decomposition(2), on_event=events.append)
    assert result["stop_reason"] == "stalled_stop"
    assert result["policy_actions"] == [0, 0, 0]
    assert result["native_actions"] == [] and result["completed_subgoals"] == []
    assert completion.tracker.active_steps == 0 and completion.confirmation_count == 0
    assert model.calls == scorer.score.call_count == 1
    decisions = [event for event in events if event["kind"] == "decision"]
    assert [event["completion_observed"] for event in decisions] == [True, False, False]
    assert decisions[0]["probability"] > 0.999
    assert result["suppressed_stops"] == 3


def test_new_executed_states_allow_completion_and_stall_count_resets():
    model = ConstantClassifier()
    completion = LearnedCompletionController(model, min_steps=1, confirmation_frames=2)
    result = run(Policy([0, 1, 0, 1, 0]), completion=completion, max_stalled_stops=2)
    assert result["native_actions"] == [1, 1, 0]
    assert result["stop_reason"] == "final_confirmed"
    assert model.calls == 3 and completion.tracker.active_steps == 2


def test_execution_clock_counts_macro_primitives_without_duplicate_observations():
    model = ConstantClassifier()
    completion = LearnedCompletionController(model, min_steps=3, confirmation_frames=2)
    original = decomposition()
    goal = original.subgoals[0]
    short_goal = Subgoal(goal.id, goal.action, goal.landmark, goal.landmark_type, goal.termination, 3)
    short_decomposition = Decomposition(
        original.episode_id, original.instruction, original.instruction_sha256, original.backend, (short_goal,)
    )
    result = evaluate_episode(
        Environment(),
        Policy([9, 1]),
        completion,
        SimpleNamespace(score=lambda *args: (0.5, None)),
        None,
        task(),
        short_decomposition,
    )
    assert result["native_actions"] == [1, 1, 1, 0]
    assert result["stop_reason"] == "final_timeout"
    assert completion.tracker.active_steps == 3 and model.calls == 2


def test_explicit_completion_clock_rejects_repeated_or_backwards_states():
    model = ConstantClassifier()
    completion = LearnedCompletionController(model)
    kwargs = dict(score_current=0.5, score_next=None, action_id=0, is_final=True, max_steps=10)
    initial = completion.observe(**kwargs, elapsed_steps=0)
    assert initial.active_steps == 0 and not initial.confirmed and not initial.timed_out
    with pytest.raises(ValueError, match="must advance"):
        completion.observe(**kwargs, elapsed_steps=0)
    completion.observe(**kwargs, elapsed_steps=3)
    with pytest.raises(ValueError, match="must advance"):
        completion.observe(**kwargs, elapsed_steps=2)
    assert model.calls == 2
    confirmed = completion.observe(**kwargs, elapsed_steps=4)
    assert confirmed.confirmed and confirmed.active_steps == 4


def test_legacy_completion_observation_clock_is_unchanged():
    completion = LearnedCompletionController(ConstantClassifier())
    kwargs = dict(score_current=0.5, score_next=None, action_id=1, is_final=True, max_steps=10)
    assert completion.observe(**kwargs).active_steps == 1
    assert completion.observe(**kwargs).active_steps == 2


def test_full_instruction_mode_needs_no_classifier_and_honors_model_stop():
    policy = Policy([1, 0])
    result = evaluate_episode(Environment(), policy, None, None, None, task(), None)
    assert result["native_actions"] == [1, 0]
    assert result["stop_reason"] == "model_stop" and result["instruction_mode"] == "full"
    assert result["final_subgoal_index"] is None
    assert all(call["instruction"] == task()["instruction"]["instruction_text"] for call in policy.calls)


def test_full_instruction_preflight_needs_no_completion_checkpoint_or_cache(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/navigation/eval_airvln.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = runpy.run_path(str(script))
    check = module["preflight"]
    check.__globals__["importlib"] = SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: object()))
    monkeypatch.setenv("SUBGOAL_SIGLIP_MODEL_PATH", str(tmp_path / "missing-scorer"))
    data = tmp_path / "DATA/data/aerialvln"
    data.mkdir(parents=True)
    (data / "val_unseen.json").write_text(json.dumps({"episodes": [task()]}))
    scene = tmp_path / "ENVs/env_6"
    scene.mkdir(parents=True)
    (scene / "AirVLN.sh").write_text("")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    source = tmp_path / "src/vlnce_src"
    source.mkdir(parents=True)
    (source / "env.py").write_text("")
    args = SimpleNamespace(
        workspace=tmp_path,
        split="val_unseen",
        episodes=1,
        checkpoint=checkpoint,
        airvln_root=tmp_path,
        completion_checkpoint=tmp_path / "missing.pt",
        decompositions=tmp_path / "missing-cache",
        instruction_mode="full",
        disable_igks=True,
        history_mode="none",
    )
    assert len(check(args)) == 1
    args.instruction_mode = "subgoals"
    with pytest.raises(ValueError, match="Preflight failed"):
        check(args)


def test_dataset_selection_is_deterministic_and_does_not_omit_final_episode(tmp_path):
    folder = tmp_path / "DATA/data/aerialvln"
    folder.mkdir(parents=True)
    (folder / "val_unseen.json").write_text(json.dumps({"episodes": [task("a", 13), task("b", 6), task("c", 6)]}))
    assert [item["episode_id"] for item in read_episodes(tmp_path, "val_unseen")] == ["b", "c", "a"]
    assert [item["episode_id"] for item in read_episodes(tmp_path, "val_unseen", 1)] == ["a"]


def test_decomposition_requires_matching_instruction_and_episode(tmp_path):
    value = decomposition()
    payload = {
        "schema_version": 1,
        "episode_id": "wrong",
        "instruction": value.instruction,
        "instruction_sha256": value.instruction_sha256,
        "backend": dict(value.backend),
        "subgoals": [goal.to_dict() for goal in value.subgoals],
    }
    path = tmp_path / "episode1.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="episode ID mismatch"):
        episode_decomposition(tmp_path, task())
    payload["episode_id"] = "episode1"
    path.write_text(json.dumps(payload))
    assert episode_decomposition(tmp_path, task()).episode_id == "episode1"
    changed = task()
    changed["instruction"]["instruction_text"] = "A different instruction"
    with pytest.raises(ValueError, match="does not match"):
        episode_decomposition(tmp_path, changed)


def test_rgb_channel_conversion_is_explicit():
    rgb = np.array([[[255, 0, 0]]], dtype=np.uint8)
    assert image_from_observation({"rgb": rgb}, "RGB").getpixel((0, 0)) == (255, 0, 0)
    assert image_from_observation({"rgb": rgb}, "BGR").getpixel((0, 0)) == (0, 0, 255)


def test_native_metric_uses_horizontal_distance_and_twenty_metre_threshold():
    path = Path(__file__).resolve().parents[1] / "AirVLN/src/vlnce_src/env.py"
    if not path.is_file():
        pytest.skip("Optional AirVLN checkout is not available")
    tree = ast.parse(path.read_text())
    names = {"_update_DistanceToGoal", "_updata_Success"}
    methods = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"np": np, "EuclideanDistance3": lambda a, b: np.linalg.norm(a - b)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    state = SimpleNamespace(
        pose=SimpleNamespace(position=SimpleNamespace(x_val=0, y_val=0, z_val=1000)),
        episode_info={"goals": [{"position": [20, 0, 0]}]},
        DistanceToGoal={"_metric": 0, "_previous_position": None},
        Success={"_metric": 0},
        is_end=True,
        SUCCESS_DISTANCE=20,
    )
    env = SimpleNamespace(sim_states=[state])
    namespace["_update_DistanceToGoal"](env)
    namespace["_updata_Success"](env)
    assert state.DistanceToGoal["_metric"] == 20 and state.Success["_metric"] == 1
    state.is_end = False
    namespace["_updata_Success"](env)
    assert state.Success["_metric"] == 0


@pytest.fixture
def environment_bridge(tmp_path, monkeypatch):
    from llava.navigation import airvln_environment

    class Vector(SimpleNamespace):
        def __init__(self, x_val=0, y_val=0, z_val=0):
            super().__init__(x_val=x_val, y_val=y_val, z_val=z_val)

    class Quaternion(SimpleNamespace):
        def __init__(self, x_val=0, y_val=0, z_val=0, w_val=1):
            super().__init__(x_val=x_val, y_val=y_val, z_val=z_val, w_val=w_val)

    class Pose(SimpleNamespace):
        def __init__(self, position_val=None, orientation_val=None):
            super().__init__(position=position_val or Vector(), orientation=orientation_val or Quaternion())

    airsim = SimpleNamespace(
        Pose=Pose,
        Vector3r=Vector,
        Quaternionr=Quaternion,
        to_eularian_angles=lambda q: (0, 0, 2 * math.atan2(q.z_val, q.w_val)),
        to_quaternion=lambda p, r, y: Quaternion(z_val=math.sin(y / 2), w_val=math.cos(y / 2)),
    )
    args = SimpleNamespace(
        run_type="eval",
        collect_type="TF",
        ablate_rgb=False,
        ablate_depth=False,
        maxAction=500,
        machines_info=[{"MACHINE_IP": "127.0.0.1", "SOCKET_PORT": 31000}],
        logger_file_name="unused",
    )
    namespace = dict(
        np=np,
        math=math,
        airsim=airsim,
        copy=copy,
        args=args,
        logger=SimpleNamespace(warning=lambda *args: None),
        EuclideanDistance3=lambda a, b: np.linalg.norm(np.asarray(a) - np.asarray(b)),
        fastdtw=lambda *args, **kwargs: (0, []),
    )
    root = Path(__file__).resolve().parents[1] / "AirVLN"
    if not (root / "src/vlnce_src/env.py").is_file():
        pytest.skip("Optional AirVLN checkout is not available")
    definitions = []
    for filename, names in [
        ("utils/env_utils.py", {"SimState", "getPoseAfterMakeAction"}),
        ("src/vlnce_src/env.py", {"AirVLNENV"}),
    ]:
        definitions.extend(
            node
            for node in ast.parse((root / filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        )
    namespace["AirsimActions"] = SimpleNamespace(
        STOP=0, MOVE_FORWARD=1, TURN_LEFT=2, TURN_RIGHT=3, GO_UP=4, GO_DOWN=5, MOVE_LEFT=6, MOVE_RIGHT=7
    )
    namespace["AirsimActionSettings"] = SimpleNamespace(
        FORWARD_STEP_SIZE=5, UP_DOWN_STEP_SIZE=2, LEFT_RIGHT_STEP_SIZE=5, TURN_ANGLE=15
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + definitions,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), "native_airvln", "exec"), namespace)

    class Client:
        frames = None
        instances = []

        def __init__(self, machines):
            self.closed = False
            self.responses = 0
            self.instances.append(self)

        def run_call(self, **kwargs):
            pass

        def setPoses(self, **kwargs):
            return True

        def getImageResponses(self, **kwargs):
            self.responses += 1
            if self.frames is not None:
                return next(self.frames)
            level = 0 if self.responses == 1 else 30
            return [[(np.full((2, 2, 3), level, dtype=np.uint8), np.ones((2, 2, 1)))]]

        def closeScenes(self):
            self.closed = True

    namespace["AirVLNSimulatorClientTool"] = Client

    class Sensors:
        def __init__(self, load_scenes):
            pass

        def set_batch(self, batch):
            pass

        def get_obs_at(self, index, state):
            return (0, state.is_end, 0.0), state

    vector_tree = ast.parse((root / "utils/env_vector.py").read_text())
    formatter = next(
        node for node in ast.walk(vector_tree) if isinstance(node, ast.FunctionDef) and node.name == "_format_obs_at"
    )
    exec(compile(ast.Module(body=[formatter], type_ignores=[]), "formatter", "exec"), namespace)
    modules = {
        "src.common.param": SimpleNamespace(args=args),
        "src.vlnce_src.env": SimpleNamespace(AirVLNENV=namespace["AirVLNENV"], AirVLNSimulatorClientTool=Client),
        "utils.env_vector": SimpleNamespace(VectorEnvUtil=SimpleNamespace(_format_obs_at=namespace["_format_obs_at"])),
        "utils.env_utils": SimpleNamespace(ENV=Sensors),
    }
    monkeypatch.setattr(airvln_environment, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(airvln_environment.time, "sleep", lambda delay: None)
    monkeypatch.setattr(sys, "path", list(sys.path))

    def create(frame_timeout=1.0, frames=None, **kwargs):
        Client.frames = iter(frames) if frames is not None else None
        return airvln_environment.create_environment(
            root, tmp_path, tmp_path, "val_unseen", 500, 31000, frame_timeout=frame_timeout, **kwargs
        )

    return SimpleNamespace(create=create, airsim=airsim, client=Client, module=airvln_environment, output=tmp_path)


@pytest.mark.parametrize("frame_timeout", [0.0, 1.0])
def test_environment_bridge_executes_native_pose_updates_and_preserves_all_tasks(environment_bridge, frame_timeout):
    environment = environment_bridge.create(frame_timeout=frame_timeout)
    airsim = environment_bridge.airsim
    episode = {**task(), "start_position": [0, 0, 100], "start_rotation": [1, 0, 0, 0]}
    observation, done, info = environment.reset_episode(episode)
    assert not done and info["distance_to_goal"] == 100
    if frame_timeout:
        assert observation["rgb"].any() and environment.simulator_tool.responses == 2
    environment.step(2)
    assert airsim.to_eularian_angles(environment.sim_states[0].pose.orientation)[2] == pytest.approx(-math.pi / 12)
    environment.step(3)
    assert airsim.to_eularian_angles(environment.sim_states[0].pose.orientation)[2] == pytest.approx(0)
    environment.step(1)
    assert environment.sim_states[0].pose.position.x_val == 5
    environment.step(4)
    assert environment.sim_states[0].pose.position.z_val == 98
    assert environment.finish_episode()["done"]
    # Explicit task resets do not pass through the legacy end-of-data iterator.
    environment.reset_episode({**episode, "episode_id": "last-episode"})
    assert environment.sim_states[0].step == 0 and environment.batch[0]["episode_id"] == "last-episode"
    client = environment.simulator_tool
    environment.close()
    assert client.closed


def sensor_frame(level=30, depth=1.0):
    return [[(np.full((2, 2, 3), level, dtype=np.uint8), np.full((2, 2, 1), depth))]]


def pose_task():
    return {**task(), "start_position": [0, 0, 100], "start_rotation": [1, 0, 0, 0]}


def test_black_reset_is_retried_instead_of_counted_as_collision(environment_bridge):
    env = environment_bridge.create(frames=[sensor_frame(0, 0), sensor_frame()])
    observation, done, info = env.reset_episode(pose_task())
    assert observation["rgb"].any() and not done and not info["is_collisioned"]
    assert not list(environment_bridge.output.glob("observation_errors.jsonl"))


def test_repeated_depth_collision_after_movement_needs_no_valid_rgb_or_further_policy(environment_bridge):
    frames = [sensor_frame(), sensor_frame(0, 0), sensor_frame(0, 0)]
    env = environment_bridge.create(frames=frames)
    policy = Policy([5])
    result = evaluate_episode(env, policy, None, None, None, pose_task(), None)
    assert result["stop_reason"] == "collision" and result["native_steps"] == 1
    assert len(policy.calls) == 1 and not result["observation_rgb_valid"]
    diagnostic = json.loads((environment_bridge.output / "observation_errors.jsonl").read_text())
    assert diagnostic["last_action"] == 5 and diagnostic["near_depth_fraction"] == 1
    assert not diagnostic["initial_collision"]


def test_transient_black_depth_collision_is_not_terminal(environment_bridge):
    env = environment_bridge.create(frames=[sensor_frame(), sensor_frame(0, 0), sensor_frame()])
    env.reset_episode(pose_task())
    _, done, info = env.step(5)
    assert not done and not info["is_collisioned"]


def test_valid_rgb_initial_collision_is_reported_without_policy_inference(environment_bridge):
    env = environment_bridge.create(frames=[sensor_frame(depth=0)])
    policy = Policy([])
    result = evaluate_episode(env, policy, None, None, None, pose_task(), None)
    assert result["initial_collision"] and result["native_steps"] == 0 and not policy.calls


def test_observation_timeout_records_post_action_and_sensor_reason(environment_bridge, monkeypatch):
    from llava.navigation.airvln_observations import AirVLNObservationError

    env = environment_bridge.create(frames=[sensor_frame(), sensor_frame(depth=float("nan"))])
    env.reset_episode(pose_task())
    # Deadline, start, then elapsed check: fail after a single invalid read.
    monkeypatch.setattr(environment_bridge.module.time, "monotonic", iter([0, 0, 2, 2]).__next__)
    with pytest.raises(AirVLNObservationError, match="after_action.*last_action=5") as raised:
        env.step(5)
    assert raised.value.details["action_attempted"]
    assert raised.value.details["rgb_valid"] and not raised.value.details["depth_valid"]
    assert raised.value.details["position"][2] == 102
    assert list((environment_bridge.output / "observation_errors").glob("*.npz"))


def test_finish_episode_only_refreshes_terminal_metrics(environment_bridge):
    env = environment_bridge.create(frames=[sensor_frame()])
    env.reset_episode(pose_task())
    reads = env.simulator_tool.responses
    assert env.finish_episode()["done"]
    assert env.simulator_tool.responses == reads


def test_closed_environment_reopens_same_scene(environment_bridge):
    env = environment_bridge.create()
    env.reset_episode(pose_task())
    old = env.simulator_tool
    env.close()
    env.reset_episode(pose_task())
    assert old.closed and env.simulator_tool is not old
