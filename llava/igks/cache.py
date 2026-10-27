"""Serialization helpers for offline IGKS frame-index caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


CACHE_SCHEMA_VERSION = 1


def _artifact_fingerprint(path_value: str) -> str:
    path = Path(path_value).expanduser()
    digest = hashlib.sha256()
    if not path.exists():
        digest.update(f"missing:{path}".encode("utf-8"))
        return digest.hexdigest()
    candidates = [path] if path.is_file() else sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and (
            candidate.name == "config.json"
            or candidate.name.endswith(".safetensors")
            or candidate.name.endswith(".safetensors.index.json")
            or candidate.name.startswith("pytorch_model") and candidate.suffix == ".bin"
            or candidate.suffix in {".pt", ".pth"}
        )
    )
    for candidate in candidates:
        stat = candidate.stat()
        digest.update(str(candidate.relative_to(path) if path.is_dir() else candidate.name).encode("utf-8"))
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def dataset_fingerprint(version_dir: Path) -> str:
    """Fingerprint TFDS metadata and shard identities to reject stale caches."""
    digest = hashlib.sha256()
    metadata_files = [version_dir / "dataset_info.json"]
    metadata_files.extend(sorted(version_dir.glob("dataset_statistics_*.json")))
    for path in metadata_files:
        if not path.is_file():
            continue
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    metadata_set = {path.resolve() for path in metadata_files}
    for path in sorted(candidate for candidate in version_dir.rglob("*") if candidate.is_file()):
        if path.resolve() in metadata_set:
            continue
        stat = path.stat()
        digest.update(str(path.relative_to(version_dir)).encode("utf-8"))
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def build_cache_metadata(data_args, version_dir: Path, split: str) -> Dict[str, Any]:
    """Return all data/selector settings that affect selected frame indices."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset": "vln_history",
        "split": str(split),
        "dataset_version": version_dir.name,
        "dataset_fingerprint": dataset_fingerprint(version_dir),
        "capacity": int(data_args.history_num_frames),
        "threshold_scale": float(data_args.igks_threshold_scale),
        "redundancy_threshold": float(data_args.igks_redundancy_threshold),
        "detector_confidence": float(data_args.igks_detector_confidence),
        "device": str(data_args.igks_device),
        "spacy_model": str(data_args.igks_spacy_model),
        "bert_model_path": str(data_args.igks_bert_model_path),
        "noun_classifier_path": str(data_args.igks_noun_classifier_path),
        "siglip_model_path": str(data_args.igks_siglip_model_path),
        "detector_model_path": str(data_args.igks_detector_model_path),
        "artifact_fingerprints": {
            name: _artifact_fingerprint(str(getattr(data_args, name)))
            for name in (
                "igks_bert_model_path",
                "igks_noun_classifier_path",
                "igks_siglip_model_path",
                "igks_detector_model_path",
            )
        },
        "index_basis": "observation.history_images_local_index",
    }


def load_index_cache(path: str, expected_metadata: Dict[str, Any]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Load JSONL records and reject stale, malformed, or duplicate cache keys."""
    cache_path = Path(path).expanduser()
    if not cache_path.is_file():
        raise FileNotFoundError(f"IGKS index cache does not exist: {cache_path}")

    records: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError(f"IGKS index cache is empty: {cache_path}")
        header = json.loads(first_line)
        if header.get("_meta") != expected_metadata:
            differences = [
                key
                for key, expected in expected_metadata.items()
                if header.get("_meta", {}).get(key) != expected
            ]
            raise ValueError(
                "IGKS cache metadata does not match this training configuration. "
                f"Mismatched fields: {differences}. Regenerate the cache with matching settings."
            )

        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                key = (str(item["episode_id"]), int(item["step_index"]))
                indices = [int(index) for index in item["selected_indices"]]
                mask = [bool(value) for value in item["valid_mask"]]
                history_length = int(item["history_length"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid IGKS cache record at {cache_path}:{line_number}: {error}") from error
            capacity = int(expected_metadata["capacity"])
            if len(indices) > capacity or len(mask) != capacity or sum(mask) != len(indices):
                raise ValueError(f"Invalid IGKS frame count/mask at {cache_path}:{line_number}")
            if any(index < 0 or index >= history_length for index in indices):
                raise ValueError(f"Out-of-range history index at {cache_path}:{line_number}")
            if key in records:
                raise ValueError(f"Duplicate IGKS cache key {key} at {cache_path}:{line_number}")
            records[key] = {
                "selected_indices": indices,
                "valid_mask": mask,
                "history_length": history_length,
            }
    return records


def write_cache_record(handle, episode_id: Any, step_index: int, indices: Iterable[int], history_length: int, capacity: int) -> None:
    indices = [int(index) for index in indices]
    if len(indices) > capacity:
        raise ValueError(f"IGKS selected {len(indices)} frames, capacity is {capacity}")
    record = {
        "episode_id": str(int(episode_id)),
        "step_index": int(step_index),
        "history_length": int(history_length),
        "selected_indices": indices,
        "valid_mask": [True] * len(indices) + [False] * (capacity - len(indices)),
    }
    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
