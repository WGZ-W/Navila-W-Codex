import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from llava.model.action_head import (
    OPENFLY_ACTION_VECTORS,
    OpenFlyActionHead,
    action_ids_to_vectors,
    action_vector_to_id,
    format_openfly_action_prompt,
)
from llava.data.openfly import OpenFlyActionDataset, OpenFlyRLDSActionDataset
from llava.igks.cache import build_cache_metadata, write_cache_record


def _write_rlds_metadata(tmp_path, num_transitions=2, num_episodes=2):
    version_dir = tmp_path / "vln_history" / "1.0.0"
    version_dir.mkdir(parents=True)
    (version_dir / "dataset_info.json").write_text(
        json.dumps({"splits": [{"name": "train", "shardLengths": [str(num_episodes)]}]}), encoding="utf-8"
    )
    (version_dir / "dataset_statistics_test.json").write_text(
        json.dumps({"num_transitions": num_transitions, "num_trajectories": num_episodes}), encoding="utf-8"
    )
    return version_dir


def _offline_rlds_args(tmp_path, version_dir, keys):
    cache_path = tmp_path / "igks.jsonl"
    data_args = SimpleNamespace(
        history_num_frames=4,
        igks_mode="offline",
        igks_keyframe_cache=str(cache_path),
        igks_threshold_scale=0.5,
        igks_redundancy_threshold=0.9,
        igks_detector_confidence=0.25,
        igks_device="cpu",
        igks_spacy_model="en_core_web_sm",
        **{f"igks_{name}_path": str(tmp_path / name) for name in (
            "bert_model", "noun_classifier", "siglip_model", "detector_model"
        )},
    )
    with cache_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_meta": build_cache_metadata(data_args, version_dir, "train")}) + "\n")
        for episode_id, step_index in keys:
            write_cache_record(handle, episode_id, step_index, [0], 8, 4)
    return data_args


def test_openfly_action_mapping_round_trip():
    action_ids = torch.arange(10)
    vectors = action_ids_to_vectors(action_ids)
    assert torch.equal(vectors, OPENFLY_ACTION_VECTORS)
    assert [action_vector_to_id(vector) for vector in vectors] == list(range(10))


def test_unknown_action_vector_is_rejected():
    with pytest.raises(ValueError, match="Unknown OpenFly action vector"):
        action_vector_to_id(np.ones(8, dtype=np.float32))


def test_action_prompt_is_shared_and_validated():
    assert format_openfly_action_prompt("go to the tower").endswith("go to the tower")
    with pytest.raises(ValueError, match="non-empty"):
        format_openfly_action_prompt(" ")


def test_legacy_vertical_action_ids_are_canonicalized():
    assert OpenFlyActionDataset._coerce_action_id(-1) == 4
    assert OpenFlyActionDataset._coerce_action_id(-2) == 5


def test_rlds_dataset_accepts_root_or_dataset_directory(tmp_path):
    _write_rlds_metadata(tmp_path, num_transitions=120, num_episodes=3)
    (tmp_path / "vln_history" / "corruption").mkdir()
    data_args = SimpleNamespace(history_num_frames=4)

    from_root = OpenFlyRLDSActionDataset(tmp_path, None, None, data_args)
    from_dataset_dir = OpenFlyRLDSActionDataset(tmp_path / "vln_history", None, None, data_args)

    assert len(from_root) == 123
    assert from_root.num_episodes == 3
    assert from_root.data_root == tmp_path
    assert from_dataset_dir.data_root == tmp_path


def test_rlds_history_frames_are_trimmed_and_left_padded(tmp_path):
    _write_rlds_metadata(tmp_path, num_transitions=1, num_episodes=1)
    dataset = OpenFlyRLDSActionDataset(tmp_path, None, None, SimpleNamespace(history_num_frames=4))
    history = np.stack([np.full((2, 2, 3), value, dtype=np.uint8) for value in (1, 2)])

    frames, mask = dataset._history_images({"observation": {"history_images": history}}, "move forward", "0", 0)

    assert [np.asarray(frame)[0, 0, 0] for frame in frames] == [1, 1, 1, 2]
    assert mask == [True] * 4


@pytest.mark.parametrize("value, expected", [(None, 32), ("16", 16), ("1", 1)])
def test_rlds_episode_buffer_default_and_override(tmp_path, monkeypatch, value, expected):
    _write_rlds_metadata(tmp_path)
    if value is None:
        monkeypatch.delenv("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", raising=False)
    else:
        monkeypatch.setenv("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", value)
    dataset = OpenFlyRLDSActionDataset(tmp_path, None, None, SimpleNamespace())
    assert dataset.episode_shuffle_buffer_size == expected


@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5", ""])
def test_rlds_episode_buffer_rejects_invalid_values(tmp_path, monkeypatch, value):
    _write_rlds_metadata(tmp_path)
    monkeypatch.setenv("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", value)
    with pytest.raises(ValueError, match="OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER must be a positive integer"):
        OpenFlyRLDSActionDataset(tmp_path, None, None, SimpleNamespace())


def test_rlds_statistics_must_match_train_split(tmp_path):
    version_dir = _write_rlds_metadata(tmp_path)
    (version_dir / "dataset_info.json").write_text(
        json.dumps({"splits": [{"name": "train", "shardLengths": ["3"]}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="statistics contain 2 trajectories.*train split contains 3"):
        OpenFlyRLDSActionDataset(tmp_path, None, None, SimpleNamespace())


@pytest.mark.parametrize(
    "keys, message",
    [
        ([(0, 0), (1, 0)], "contains 2 raw steps.*requires 4 raw steps"),
        ([(0, 0), (0, 1), (0, 2), (0, 3)], "covers 1 episodes.*contains 2"),
        ([(0, 0), (0, 2), (1, 0), (1, 1)], "contiguous from zero"),
        ([(0, -1), (0, 0), (1, 0), (1, 1)], "Negative offline IGKS step index"),
    ],
)
def test_offline_rlds_rejects_incomplete_episode_coverage(tmp_path, keys, message):
    version_dir = _write_rlds_metadata(tmp_path)
    data_args = _offline_rlds_args(tmp_path, version_dir, keys)
    with pytest.raises(ValueError, match=message):
        OpenFlyRLDSActionDataset(tmp_path, None, None, data_args)


@pytest.mark.parametrize("mode", ["disabled", "online", "offline"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("prefetch", [0, 1])
def test_rlds_stream_length_includes_first_action_and_terminal_stop(tmp_path, monkeypatch, mode, shuffle, prefetch):
    tf = pytest.importorskip("tensorflow")
    tfds = pytest.importorskip("tensorflow_datasets")
    monkeypatch.setenv("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", "16")
    monkeypatch.setenv("OPENFLY_RLDS_SHUFFLE_BUFFER", "7")
    monkeypatch.setenv("OPENFLY_RLDS_PREFETCH", str(prefetch))
    shuffle_buffers = []
    original_shuffle = tf.data.Dataset.shuffle

    def record_shuffle(self, buffer_size, *args, **kwargs):
        shuffle_buffers.append(buffer_size)
        return original_shuffle(self, buffer_size, *args, **kwargs)

    monkeypatch.setattr(tf.data.Dataset, "shuffle", record_shuffle)
    version_dir = _write_rlds_metadata(tmp_path)
    keys = [(episode, step) for episode in (0, 1) for step in (0, 1)]
    data_args = _offline_rlds_args(tmp_path, version_dir, keys) if mode == "offline" else SimpleNamespace(igks_mode=mode)
    dataset = OpenFlyRLDSActionDataset(
        tmp_path, None, None, data_args, SimpleNamespace(do_train=shuffle, seed=42)
    )
    steps = tf.data.Dataset.from_tensor_slices({
        "action": OPENFLY_ACTION_VECTORS[[9, 0]].numpy(),
        "is_last": [False, True],
    })
    episodes = tf.data.Dataset.from_tensors({
        "steps": steps, "episode_metadata": {"episode_id": tf.constant(0, dtype=tf.int32)}
    }).concatenate(tf.data.Dataset.from_tensors({
        "steps": steps, "episode_metadata": {"episode_id": tf.constant(1, dtype=tf.int32)}
    }))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    episodes = episodes.with_options(options)
    read_calls = []
    prefetch_calls = []
    interleave_calls = []
    original_prefetch = tf.data.Dataset.prefetch
    original_interleave = tf.data.Dataset.interleave

    def as_dataset(**kwargs):
        read_calls.append(kwargs)
        return episodes

    def record_prefetch(self, buffer_size, *args, **kwargs):
        prefetch_calls.append(buffer_size)
        return original_prefetch(self, buffer_size, *args, **kwargs)

    def record_interleave(self, *args, **kwargs):
        interleave_calls.append(kwargs)
        return original_interleave(self, *args, **kwargs)

    monkeypatch.setattr(tf.data.Dataset, "prefetch", record_prefetch)
    monkeypatch.setattr(tf.data.Dataset, "interleave", record_interleave)
    monkeypatch.setattr(tfds, "builder", lambda *args, **kwargs: SimpleNamespace(as_dataset=as_dataset))
    monkeypatch.setattr(dataset, "_transform_step", lambda step, episode, index: (
        str(int(episode)), int(index), action_vector_to_id(step["action"])
    ))
    samples = list(dataset)
    assert shuffle_buffers == ([16, 7] if shuffle else [])
    assert prefetch_calls == ([1] if prefetch else [])
    assert interleave_calls[0]["cycle_length"] == 2
    assert interleave_calls[0]["num_parallel_calls"] == 1
    read = read_calls[0]["read_config"]
    assert read.skip_prefetch and not read.try_autocache
    assert read.num_parallel_calls_for_decode == read.num_parallel_calls_for_interleave_files == 1
    assert len(samples) == len(dataset) == 4
    assert sorted(samples) == [("0", 0, 9), ("0", 1, 0), ("1", 0, 9), ("1", 1, 0)]
    if mode == "offline":
        assert {(episode, index) for episode, index, _ in samples} == set(dataset.keyframe_indices)


def test_pool_last_token_handles_left_and_right_padding():
    hidden_states = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    attention_mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
    pooled = OpenFlyActionHead.pool_last_token(hidden_states, attention_mask)
    assert torch.equal(pooled[0], hidden_states[0, 1])
    assert torch.equal(pooled[1], hidden_states[1, 2])


def test_action_head_outputs_ten_logits_and_backpropagates():
    head = OpenFlyActionHead(hidden_size=8, dropout=0.0)
    hidden_states = torch.randn(3, 5, 8, requires_grad=True)
    attention_mask = torch.ones(3, 5, dtype=torch.bool)
    logits = head(hidden_states, attention_mask)
    assert logits.shape == (3, 10)
    logits.sum().backward()
    assert hidden_states.grad is not None
