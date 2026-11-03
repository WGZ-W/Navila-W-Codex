"""Check exact image snapshots and non-mutating hooks using tiny CPU modules."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from llava.navigation.airvln import evaluate_episode, image_from_observation
from llava.navigation.image_diagnostics import ImageInputRecorder


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, pixel_values):
        self.calls += 1
        return pixel_values


class History(torch.nn.Module):
    def forward(self, images, valid_mask=None):
        return images.mean()


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tower = torch.nn.Module()
        self.tower.vision_tower = Vision()
        self.tower.image_processor = SimpleNamespace(
            do_normalize=True,
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
            do_rescale=True,
            rescale_factor=1 / 255,
            size={"height": 2, "width": 2},
        )
        self.history = History()
        self.head = torch.nn.Linear(3, 10)

    def get_vision_tower(self):
        return self.tower

    def get_history_mamba(self):
        return self.history

    def get_action_head(self):
        return self.head


def inputs():
    raw = np.full((2, 2, 3), [0, 0, 255], dtype=np.uint8)
    image = image_from_observation({"rgb": raw}, "BGR")
    current = (torch.tensor(np.asarray(image).copy()).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    return raw, image, current.unsqueeze(0)


def capture_args(image, decision=0, step=0):
    return dict(
        episode_id="episode1",
        native_step=step,
        decision_index=decision,
        instruction="take off",
        history=[image],
        mask=[True, False, False, False],
    )


def test_records_raw_corrected_and_exact_encoder_tensors(tmp_path):
    policy, recorder = Policy(), ImageInputRecorder(tmp_path)
    raw, image, current = inputs()
    recorder.observe("episode1", 0, {"rgb": raw}, image, "BGR")
    history = torch.zeros(1, 4, 3, 2, 2)
    history[:, 0] = current
    original = current.clone()
    parameters = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    with recorder.capture(policy, **capture_args(image)):
        pixels = policy.tower.vision_tower(pixel_values=current.half())
        policy.history(history, valid_mask=torch.tensor([[True, False, False, False]]))
        logits = policy.head(pixels.mean((2, 3)).float())
    folder = tmp_path / "episode1/decision-000000-step-000000"
    recorded = torch.load(folder / "current_input-00.pt", weights_only=True)
    assert recorded.dtype == torch.float16 and torch.equal(recorded, current.half())
    assert torch.equal(torch.load(folder / "history_input-00.pt", weights_only=True), history)
    assert torch.equal(current, original)
    assert policy.tower.vision_tower.calls == 1
    assert all(torch.equal(parameter, parameters[name]) for name, parameter in policy.named_parameters())
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["history_inputs"][0]["valid_mask"] == [[True, False, False, False]]
    assert metadata["current_inputs"][0]["all_finite"]
    actions = json.loads((folder / "action_probabilities.json").read_text())
    assert actions["predicted_action"] == logits.argmax(-1).tolist()
    assert np.allclose(actions["probabilities"], logits.detach().softmax(-1).numpy())
    assert Image.open(tmp_path / "episode1/frame-000000/raw_as_rgb.png").getpixel((0, 0)) == (0, 0, 255)
    assert Image.open(tmp_path / "episode1/frame-000000/policy_rgb.png").getpixel((0, 0)) == (255, 0, 0)
    assert Image.open(folder / "current_input-00-frame-00.png").getpixel((0, 0)) == (255, 0, 0)
    assert Image.open(folder / "comparison.png").size == (1152, 320)
    assert not policy.tower.vision_tower._forward_pre_hooks and not policy.head._forward_hooks


def test_hooks_are_removed_if_model_forward_fails(tmp_path):
    policy, recorder = Policy(), ImageInputRecorder(tmp_path)
    _, image, _ = inputs()
    with pytest.raises(RuntimeError, match="inference failed"):
        with recorder.capture(policy, **capture_args(image)):
            raise RuntimeError("inference failed")
    assert not policy.tower.vision_tower._forward_pre_hooks
    assert not policy.history._forward_pre_hooks
    assert not policy.head._forward_hooks
    assert (tmp_path / "episode1/decision-000000-step-000000/metadata.json").exists()


def test_limits_bound_both_native_frames_and_repeated_decisions(tmp_path):
    policy, recorder = Policy(), ImageInputRecorder(tmp_path, max_frames=1)
    raw, image, _ = inputs()
    recorder.observe("episode1", 1, {"rgb": raw}, image, "RGB")
    with recorder.capture(policy, **capture_args(image, decision=1)):
        assert not policy.head._forward_hooks
    assert not list(tmp_path.iterdir())
    recorder.observe("episode1", 0, {"rgb": raw}, image, "BGR")
    path = tmp_path / "episode1/frame-000000/observation.json"
    original = path.read_text()
    recorder.observe("episode1", 0, {"rgb": np.zeros_like(raw)}, image, "BGR")
    assert path.read_text() == original


def test_inverse_normalization_does_not_stretch_contrast():
    processor = SimpleNamespace(
        do_normalize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3, do_rescale=True, rescale_factor=1 / 255
    )
    assert ImageInputRecorder._preview(torch.full((3, 2, 2), -1.0), processor).getpixel((0, 0)) == (0, 0, 0)
    assert ImageInputRecorder._preview(torch.zeros(3, 2, 2), processor).getpixel((0, 0)) == (128, 128, 128)


def test_recorder_keeps_nonfinite_tensor_and_marks_preview_unavailable(tmp_path):
    _, _, current = inputs()
    current[0, 0, 0, 0] = float("nan")
    recorder = ImageInputRecorder(tmp_path)
    record = recorder._save_tensor(tmp_path, "bad", current, Policy().tower.image_processor)
    assert not record["all_finite"] and record["previews"] == []
    assert torch.isnan(torch.load(tmp_path / "bad.pt", weights_only=True)).any()


def test_adapter_records_terminal_frame_without_extra_policy_call():
    raw, _, _ = inputs()
    observations = {"rgb": raw}
    info = {"distance_to_goal": 100, "is_collisioned": False}
    env = SimpleNamespace(
        reset_episode=Mock(return_value=(observations, False, info)),
        step=Mock(side_effect=[(observations, False, info), (observations, True, info)]),
    )
    policy = SimpleNamespace(predict_action=Mock(side_effect=[1, 0]))
    diagnostic = SimpleNamespace(observe=Mock(), capture=Mock(side_effect=lambda *args, **kwargs: nullcontext()))
    result = evaluate_episode(
        env,
        policy,
        None,
        None,
        None,
        {"episode_id": "episode1", "scene_id": 6, "instruction": {"instruction_text": "go forward"}},
        None,
        diagnostics=diagnostic,
    )
    assert result["stop_reason"] == "model_stop"
    assert policy.predict_action.call_count == diagnostic.capture.call_count == 2
    assert [call.args[1] for call in diagnostic.observe.call_args_list] == [0, 1, 2]
