"""Exercise full-data preparation without loading models or using a simulator."""

import io
import json
import pickle
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import lmdb
import numpy as np
import pytest

from llava.data.airvln import AirVLNActionDataset, validate_collected_coverage, validate_complete_coverage
from llava.data.airvln_prepare import digest, read_train_groups
from llava.data.airvln_episode_cache import (
    EpisodeRGBArchives,
    _EpisodeUnpickler,
    episode_archive_paths,
    validate_episode,
)
from llava.navigation.airvln_observations import AirVLNEnvironmentError, AirVLNObservationError

ROOT = Path(__file__).resolve().parents[1]


def episode(index):
    return {
        "episode_id": f"e{index}",
        "trajectory_id": f"t{index}",
        "scene_id": 1,
        "actions": [4, 0],
        "reference_path": [[0, 0, 0, 0, 0, 0], [0, 0, -2, 0, 0, 0]],
        "start_position": [0, 0, 0],
        "start_rotation": [1, 0, 0, 0],
        "instruction": {"instruction_text": "rise and stop"},
    }


def payload():
    return [
        {
            "rgb": np.full((2, 2, 2, 3), 20, dtype=np.uint8),
            "pose": np.array([[0, 0, 0, 1, 0, 0, 0], [0, 0, -2, 1, 0, 0, 0]], dtype=np.float64),
        },
        np.array([0, 4]),
        np.array([4, 0]),
    ]


def test_collect_reopens_scene_and_replays_from_start_after_pose_timeout():
    from scripts.navigation.collect_airvln_pickle_cache import collect_episode

    task, expected = episode(0), payload()
    frames = expected[0]
    observations = [
        ({name: values[step] for name, values in frames.items()}, False, {})
        for step in range(len(task["actions"]))
    ]
    environment = Mock()
    environment.reset_episode.side_effect = [observations[0], observations[0]]
    environment.step.side_effect = [
        AirVLNEnvironmentError("pose RPC returned false", {"stage": "set_pose"}),
        observations[1],
    ]
    collected, failure = collect_episode(environment, task, scene_retries=2, progress="t0")

    assert failure is None
    np.testing.assert_array_equal(collected[0]["rgb"], frames["rgb"])
    np.testing.assert_array_equal(collected[2], task["actions"])
    assert environment.mock_calls == [
        call.reset_episode(task),
        call.step(4),
        call.close(),
        call.reset_episode(task),
        call.step(4),
    ]


@pytest.mark.parametrize(
    "error",
    [
        AirVLNEnvironmentError("pose timeout", {"stage": "set_pose"}),
        AirVLNObservationError("image timeout", {"reason": "no_sensor_response"}),
    ],
)
def test_collect_propagates_exhausted_scene_failure(error):
    from scripts.navigation.collect_airvln_pickle_cache import collect_episode

    environment = Mock()
    environment.reset_episode.side_effect = error
    with pytest.raises(AirVLNEnvironmentError, match="timeout"):
        collect_episode(environment, episode(0), scene_retries=2, progress="t0")
    assert environment.reset_episode.call_count == 3
    assert environment.close.call_count == 2


def test_collect_skips_invalid_rgb_without_reopening_scene():
    from scripts.navigation.collect_airvln_pickle_cache import collect_episode

    environment = Mock()
    environment.reset_episode.side_effect = AirVLNObservationError("black frame", {"reason": "invalid_rgb"})
    collected, failure = collect_episode(environment, episode(0), scene_retries=2, progress="t0")
    assert collected is None and failure["details"]["reason"] == "invalid_rgb"
    environment.reset_episode.assert_called_once()
    environment.close.assert_not_called()


def test_episode_pose_uses_native_wxyz_quaternion_order():
    task, value = episode(0), payload()
    for reference in task["reference_path"]:
        reference[5] = 0.6
    value[0]["pose"][:, 3:7] = [np.cos(0.3), 0, 0, np.sin(0.3)]
    assert validate_episode(value, task) is value[0]["rgb"]


def test_legacy_tensor_dictionary_loads_without_importing_airvln(monkeypatch):
    module = ModuleType("Model.utils.tensor_dict")
    module.TensorDict = type("TensorDict", (dict,), {"__module__": module.__name__})
    for name in ("Model", "Model.utils", "Model.utils.tensor_dict"):
        monkeypatch.setitem(sys.modules, name, module if name.endswith("tensor_dict") else ModuleType(name))
    value = pickle.dumps(module.TensorDict(rgb=np.ones((2, 2, 3), dtype=np.uint8)), protocol=5)
    for name in ("Model.utils.tensor_dict", "Model.utils", "Model"):
        monkeypatch.delitem(sys.modules, name)
    result = _EpisodeUnpickler(io.BytesIO(value)).load()
    assert type(result) is dict and result["rgb"].shape == (2, 2, 3)
    assert "Model" not in sys.modules


@pytest.mark.parametrize("problem", ["oracle", "previous", "xyz", "yaw", "black", "features", "terminal"])
def test_episode_cache_rejects_misaligned_or_invalid_samples(problem):
    value = payload()
    if problem == "oracle":
        value[2][0] = 1
    elif problem == "previous":
        value[1][0] = 4
    elif problem == "xyz":
        value[0]["pose"][0, 0] += 1
    elif problem == "yaw":
        value[0]["pose"][0, 3:7] = [np.cos(0.1), 0, 0, np.sin(0.1)]
    elif problem == "black":
        value[0]["rgb"][0] = 0
    elif problem == "features":
        value[0].pop("rgb")
    elif problem == "terminal":
        value[2] = value[2][:-1]
    with pytest.raises(ValueError):
        validate_episode(value, episode(0))


@pytest.fixture
def source(tmp_path):
    workspace = tmp_path / "workspace"
    folder = workspace / "DATA/data/aerialvln"
    folder.mkdir(parents=True)
    (folder / "train.json").write_text(json.dumps({"episodes": [episode(i) for i in range(3)]}))
    for split in ("val_seen", "val_unseen"):
        (folder / f"{split}.json").write_text('{"episodes": []}')
    archive_root = tmp_path / "archives"
    archive_root.mkdir()
    path = archive_root / "train"
    with lmdb.open(str(path), map_size=1024**2) as database:
        with database.begin(write=True) as transaction:
            for index in (0, 2):
                transaction.put(f"e{index}".encode(), pickle.dumps(payload(), protocol=5))
    (archive_root / "scene_1").mkdir()
    with lmdb.open(str(archive_root / "scene_1_rgb"), map_size=1024**2):
        pass
    return workspace, archive_root, tmp_path / "prepared"


def prepare(source, monkeypatch, *options, require_complete=True):
    workspace, archives, output = source
    script = ROOT / "scripts/navigation/prepare_airvln_training.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--workspace",
            str(workspace),
            "--episode-cache-root",
            str(archives),
            "--output",
            str(output),
            "--allow-partial",
            *(["--require-complete"] if require_complete else []),
            *options,
        ],
    )
    runpy.run_path(str(script), run_name="__main__")


def test_incomplete_cache_cannot_create_formal_training_manifests(source, monkeypatch):
    assert [p.name for p in episode_archive_paths(source[1])] == ["train"]
    with pytest.raises(ValueError, match="Incomplete compatible train coverage"):
        prepare(source, monkeypatch)
    assert not (source[2] / "train.json").exists()
    coverage = json.loads((source[2] / "coverage.json").read_text())
    assert not coverage["complete_compatible_train"] and coverage["selected_complete_trajectories"] == 2


def test_collected_only_snapshot_accepts_missing_data_without_a_simulator(source, monkeypatch):
    from llava.navigation import airvln_environment

    def no_collection(*args, **kwargs):
        raise AssertionError("cache-only preparation cannot collect")

    monkeypatch.setattr(airvln_environment, "create_environment", no_collection)
    prepare(source, monkeypatch, "--collected-only", require_complete=False)
    args = SimpleNamespace(history_num_frames=4, enable_igks=False, igks_mode="disabled")
    train, dev = [AirVLNActionDataset(source[2] / f"{name}.json", None, None, args) for name in ("train", "dev")]
    validate_collected_coverage(train, dev)
    coverage = json.loads((source[2] / "coverage.json").read_text())
    assert coverage["collected_only"] and not coverage["complete_compatible_train"]
    assert coverage["selected_complete_trajectories"] == 2
    assert coverage["rejected_trajectories"][0]["trajectory_id"] == "t1"
    assert {r["trajectory_id"] for r in train.trajectories + dev.trajectories} == {"t0", "t2"}
    for dataset in (train, dev):
        dataset.meta["coverage"]["selected_ids_sha256"] = "changed"
    with pytest.raises(ValueError, match="audited collected-data snapshot"):
        validate_collected_coverage(train, dev)


@pytest.mark.parametrize("flag", ["--collect", "--collect-missing", "--max-trajectories"])
def test_collected_only_rejects_new_collection_or_truncation(source, monkeypatch, flag):
    options = ["--collected-only", flag] + (["2"] if flag == "--max-trajectories" else [])
    with pytest.raises(SystemExit) as error:
        prepare(source, monkeypatch, *options, require_complete=False)
    assert error.value.code == 2 and not source[2].exists()


def test_collected_only_reuses_exports_from_previous_collection_policy(source, monkeypatch):
    from PIL import Image
    from llava.navigation import airvln_environment

    workspace, archive_root, output = source
    group = read_train_groups(workspace)["t0"]
    previous_source = {
        "workspace": str(workspace.resolve()),
        "rgb_order": "RGB",
        "frame_source": "episode_lmdb",
        "episode_archives": [str(p) for p in episode_archive_paths(archive_root)],
        "collect_missing": True,
    }
    previous_signature = digest([group["signature"], previous_source])
    folder = output / "frames/t0"
    folder.mkdir(parents=True)
    for step in range(2):
        Image.new("RGB", (2, 2), (50, 50, 50)).save(folder / f"{step:06d}.png")
    marker = folder / "validated.json"
    marker.write_text(json.dumps({"signature": previous_signature, "num_steps": 2, "origin": "simulator"}))
    original = EpisodeRGBArchives.read

    def read(self, row):
        assert row["trajectory_id"] != "t0", "existing exported trajectory should be reused"
        return original(self, row)

    def no_collection(*args, **kwargs):
        raise AssertionError("no new collection")

    monkeypatch.setattr(EpisodeRGBArchives, "read", read)
    monkeypatch.setattr(airvln_environment, "create_environment", no_collection)
    prepare(source, monkeypatch, "--collected-only", require_complete=False)
    assert Image.open(folder / "000000.png").getpixel((0, 0)) == (50, 50, 50)
    assert json.loads(marker.read_text())["signature"] != previous_signature
    rows = [
        row for name in ("train", "dev") for row in json.loads((output / f"{name}.json").read_text())["trajectories"]
    ]
    assert next(row for row in rows if row["trajectory_id"] == "t0")["frame_origin"] == "simulator"


@pytest.mark.parametrize("invalid_cached_candidate", [False, True])
def test_hybrid_preparation_renders_only_missing_trajectory_and_resumes(source, monkeypatch, invalid_cached_candidate):
    from llava.navigation import airvln_environment
    from llava.data.airvln_episode_cache import EpisodeRGBArchives

    if invalid_cached_candidate:
        candidate = payload()
        candidate[0]["pose"][1, 2] = -9
        with lmdb.open(str(source[1] / "train"), map_size=1024**2) as database:
            with database.begin(write=True) as transaction:
                transaction.put(b"e1", pickle.dumps(candidate, protocol=5))
    calls = []

    class Environment:
        def reset_episode(self, task):
            calls.append(("reset", task["trajectory_id"]))
            self.step_index = 0
            return self.observation()

        def observation(self):
            return (
                {"rgb": np.full((2, 2, 3), 50 + self.step_index, dtype=np.uint8)},
                False,
                {"trajectory": [[0, 0, -2 * self.step_index, 0, 0, 0, 1]]},
            )

        def step(self, action):
            calls.append(("action", action))
            self.step_index += 1
            return self.observation()

        def close(self):
            calls.append(("close",))

    monkeypatch.setattr(airvln_environment, "create_environment", lambda *args, **kwargs: Environment())
    prepare(source, monkeypatch, "--collect-missing")
    assert calls == [("reset", "t1"), ("action", 4), ("close",)]
    args = SimpleNamespace(history_num_frames=4, enable_igks=False, igks_mode="disabled")
    train, dev = [AirVLNActionDataset(source[2] / f"{name}.json", None, None, args) for name in ("train", "dev")]
    validate_complete_coverage(train, dev)
    rows = train.trajectories + dev.trajectories
    assert {r["trajectory_id"]: r["frame_origin"] for r in rows} == {
        "t0": "episode_lmdb",
        "t1": "simulator",
        "t2": "episode_lmdb",
    }
    from PIL import Image

    assert Image.open(source[2] / "frames/t1/000000.png").getpixel((0, 0)) == (50, 50, 50)
    assert Image.open(source[2] / "frames/t1/000001.png").getpixel((0, 0)) == (51, 51, 51)

    def no_replay(*args, **kwargs):
        raise AssertionError("validated exports should be reused")

    monkeypatch.setattr(airvln_environment, "create_environment", no_replay)
    monkeypatch.setattr(EpisodeRGBArchives, "read", no_replay)
    prepare(source, monkeypatch, "--collect-missing")
    train.meta["coverage"]["eligible_ids_sha256"] = "changed"
    with pytest.raises(ValueError, match="complete compatible train coverage"):
        validate_complete_coverage(train, dev)


@pytest.mark.parametrize("invalid_record", ["labels", "missing_legacy_class"])
def test_episode_reader_retries_another_archive_before_rendering(source, invalid_record):
    invalid = payload()
    invalid[2][0] = 1
    with lmdb.open(str(source[1] / "train"), map_size=1024**2) as database:
        with database.begin(write=True) as transaction:
            value = (
                pickle.dumps(invalid, protocol=5)
                if invalid_record == "labels"
                else b"cmissing_legacy_module\nUnknownClass\n."
            )
            transaction.put(b"e0", value)
    alternate = source[1] / "scene_2"
    with lmdb.open(str(alternate), map_size=1024**2) as database:
        with database.begin(write=True) as transaction:
            transaction.put(b"e0", pickle.dumps(payload(), protocol=5))
    reader = EpisodeRGBArchives(episode_archive_paths(source[1]))
    try:
        frames, provenance = reader.read({"episode": episode(0), "episodes": [{"episode_id": "e0"}]})
        assert frames.shape == (2, 2, 2, 3) and Path(provenance["archive"]).name == "scene_2"
    finally:
        reader.close()


def test_collection_failure_saves_partial_coverage_without_formal_manifests(source, monkeypatch):
    from llava.navigation import airvln_environment

    closed = []

    class Unavailable:
        def reset_episode(self, task):
            raise RuntimeError("simulator unavailable")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(airvln_environment, "create_environment", lambda *args, **kwargs: Unavailable())
    with pytest.raises(RuntimeError, match="simulator unavailable"):
        prepare(source, monkeypatch, "--collect-missing")
    coverage = json.loads((source[2] / "coverage.json").read_text())
    assert not coverage["complete_compatible_train"]
    assert coverage["selected_complete_trajectories"] == 1 and "simulator unavailable" in coverage["error"]
    assert not (source[2] / "train.json").exists() and closed == [True]


def test_output_io_failure_does_not_trigger_simulator_collection(source, monkeypatch):
    from PIL import Image
    from llava.navigation import airvln_environment

    def fail_save(*args, **kwargs):
        raise OSError("disk full")

    def no_collection(*args, **kwargs):
        raise AssertionError("output errors must not trigger rendering")

    monkeypatch.setattr(Image.Image, "save", fail_save)
    monkeypatch.setattr(airvln_environment, "create_environment", no_collection)
    with pytest.raises(OSError, match="disk full"):
        prepare(source, monkeypatch, "--collect-missing")
    coverage = json.loads((source[2] / "coverage.json").read_text())
    assert coverage["selected_complete_trajectories"] == 0 and "disk full" in coverage["error"]
