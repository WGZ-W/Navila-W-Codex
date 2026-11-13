"""Read trusted AirVLN episode archives without importing its legacy trainer."""

import io
import pickle
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from llava.data.airvln_prepare import validate_rgb


class _EpisodeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Only the dictionary payload is needed. Importing the old TensorDict
        # would require AirVLN's Model package on sys.path.
        if module == "Model.utils.tensor_dict" and name == "TensorDict":
            return dict
        return super().find_class(module, name)


def episode_archive_paths(root=None, explicit=()):
    paths = list(explicit)
    if root is not None:
        root = Path(root)
        if not root.is_dir():
            raise ValueError(f"Episode cache root does not exist: {root}")
        paths += sorted(
            (p for p in root.iterdir() if p.name in ("train", "train_2") or p.name.startswith("scene_")),
            key=lambda p: (p.name not in ("train", "train_2"), p.name),
        )
    result = []
    for path in paths:
        path = Path(path).resolve()
        if path.name.endswith(("_rgb", "_depth")):
            continue
        if (path / "data.mdb").is_file() and path not in result:
            result.append(path)
        elif path in [Path(p).resolve() for p in explicit] and not (path / "data.mdb").is_file():
            raise ValueError(f"Episode LMDB does not exist: {path}")
    if not result:
        raise ValueError("No episode LMDB archives found")
    return result


def validate_episode(payload, episode):
    if not isinstance(payload, (list, tuple)) or len(payload) != 3 or not isinstance(payload[0], dict):
        raise ValueError("Require [observations, previous_actions, oracle_actions] episode payload")
    observations, previous, labels = payload
    expected = np.asarray(episode["actions"], dtype=np.int64)
    labels, previous = np.asarray(labels), np.asarray(previous)
    if (
        labels.shape != expected.shape
        or not np.issubdtype(labels.dtype, np.integer)
        or not np.array_equal(labels, expected)
    ):
        raise ValueError("Cached oracle actions differ from annotation; no step shifting or relabeling is allowed")
    if previous.shape != expected.shape or not np.array_equal(previous, np.concatenate(([0], expected[:-1]))):
        raise ValueError("Cached previous actions are not aligned to pre-action observations")
    rgb, poses = np.asarray(observations.get("rgb")), np.asarray(observations.get("pose"))
    if rgb.ndim != 4 or rgb.shape[0] != len(expected) or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Require per-step raw uint8 RGB including STOP, received {rgb.shape}/{rgb.dtype}")
    if poses.shape != (len(expected), 7) or not np.isfinite(poses).all():
        raise ValueError("Require finite cached pre-action XYZ/WXYZ poses")
    reference = np.asarray(episode["reference_path"], dtype=np.float64)
    if reference.shape != (len(expected), 6) or not np.isfinite(reference).all():
        raise ValueError("Require one finite reference XYZ/pitch/roll/yaw pose per action")
    if not np.allclose(poses[:, :3], reference[:, :3], atol=0.02, rtol=0):
        raise ValueError("Cached XYZ poses differ from reference_path")
    # Native VectorEnvUtil._format_obs_at stores WXYZ in observations['pose'].
    # The environment's trajectory lists instead use XYZW.
    qw, qx, qy, qz = poses[:, 3:7].T
    if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, atol=0.002, rtol=0):
        raise ValueError("Cached orientation quaternions are not normalized")
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    difference = yaw - reference[:, 5]
    if np.any(np.abs(np.arctan2(np.sin(difference), np.cos(difference))) > 0.002):
        raise ValueError("Cached headings differ from reference_path")
    for frame in rgb:
        validate_rgb(frame)
    return rgb


class EpisodeRGBArchives:
    """Process one episode at a time; retry equivalent instruction records."""

    def __init__(self, paths):
        import lmdb

        self.stack = ExitStack()
        self.archives = []
        try:
            for path in paths:
                database = self.stack.enter_context(
                    lmdb.open(str(path), readonly=True, lock=False, readahead=False, max_readers=2)
                )
                self.archives.append((path, database))
        except Exception:
            self.close()
            raise

    def read(self, group):
        errors, found = [], False
        for path, database in self.archives:
            with database.begin(buffers=True) as transaction:
                for variant in group["episodes"]:
                    eid = variant["episode_id"]
                    value = transaction.get(eid.encode())
                    if value is None:
                        continue
                    found = True
                    try:
                        # These are the user's trusted local pickle archives.
                        payload = _EpisodeUnpickler(io.BytesIO(value)).load()
                        rgb = validate_episode(payload, group["episode"])
                        return rgb, {"archive": str(path), "episode_id": eid}
                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        EOFError,
                        pickle.UnpicklingError,
                        ImportError,
                        AttributeError,
                    ) as error:
                        errors.append(f"{path.name}/{eid}: {error}")
                        payload = None
        reason = "; ".join(errors[:3]) if found else "No episode record for this trajectory"
        raise ValueError(reason)

    def close(self):
        self.stack.close()
