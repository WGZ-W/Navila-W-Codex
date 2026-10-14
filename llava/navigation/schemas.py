"""Validated data contracts for cached instruction decompositions."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = 1
LANDMARK_TYPES = frozenset({"scene", "object"})
MAX_SUBGOALS = 32


class DecompositionValidationError(ValueError):
    pass


def normalize_instruction(instruction: str) -> str:
    if not isinstance(instruction, str) or not instruction.strip():
        raise DecompositionValidationError("instruction must be a non-empty string")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", instruction).strip()).lower()


def instruction_sha256(instruction: str) -> str:
    return hashlib.sha256(normalize_instruction(instruction).encode("utf-8")).hexdigest()


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DecompositionValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Subgoal:
    id: str
    action: str
    landmark: str
    landmark_type: str
    termination: str
    max_steps: int

    def __post_init__(self) -> None:
        for field_name in ("id", "action", "landmark", "termination"):
            _required_text(getattr(self, field_name), field_name)
        if self.landmark_type not in LANDMARK_TYPES:
            raise DecompositionValidationError(f"landmark_type must be one of {sorted(LANDMARK_TYPES)}")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps <= 0:
            raise DecompositionValidationError("max_steps must be a positive integer")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Subgoal":
        expected = {"id", "action", "landmark", "landmark_type", "termination", "max_steps"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DecompositionValidationError(f"subgoal fields must be exactly {sorted(expected)}")
        normalized = dict(value)
        if isinstance(normalized["id"], int) and not isinstance(normalized["id"], bool):
            normalized["id"] = f"g{normalized['id']}"
        normalized["landmark_type"] = str(normalized["landmark_type"]).strip().lower()
        return cls(**normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "action": self.action,
            "landmark": self.landmark,
            "landmark_type": self.landmark_type,
            "termination": self.termination,
            "max_steps": self.max_steps,
        }


@dataclass(frozen=True)
class Decomposition:
    episode_id: str
    instruction: str
    instruction_sha256: str
    backend: Mapping[str, Any]
    subgoals: tuple[Subgoal, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _required_text(self.episode_id, "episode_id")
        if self.schema_version != SCHEMA_VERSION:
            raise DecompositionValidationError(f"unsupported schema_version: {self.schema_version}")
        if self.instruction_sha256 != instruction_sha256(self.instruction):
            raise DecompositionValidationError("instruction_sha256 does not match instruction")
        if not isinstance(self.backend, Mapping) or not self.backend:
            raise DecompositionValidationError("backend must be a non-empty mapping")
        if not 1 <= len(self.subgoals) <= MAX_SUBGOALS:
            raise DecompositionValidationError(f"decomposition must contain 1 to {MAX_SUBGOALS} subgoals")
        ids = [subgoal.id for subgoal in self.subgoals]
        if len(ids) != len(set(ids)):
            raise DecompositionValidationError("subgoal ids must be unique")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], expected_instruction: str | None = None) -> "Decomposition":
        expected = {"schema_version", "episode_id", "instruction", "instruction_sha256", "backend", "subgoals"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise DecompositionValidationError(f"decomposition fields must be exactly {sorted(expected)}")
        instruction = _required_text(value["instruction"], "instruction")
        if expected_instruction is not None and instruction_sha256(instruction) != instruction_sha256(expected_instruction):
            raise DecompositionValidationError("cached instruction does not match the requested instruction")
        raw_subgoals = value["subgoals"]
        if not isinstance(raw_subgoals, Sequence) or isinstance(raw_subgoals, (str, bytes)):
            raise DecompositionValidationError("subgoals must be an array")
        return cls(
            episode_id=_required_text(value["episode_id"], "episode_id"),
            instruction=instruction,
            instruction_sha256=_required_text(value["instruction_sha256"], "instruction_sha256"),
            backend=dict(value["backend"]),
            subgoals=tuple(Subgoal.from_dict(item) for item in raw_subgoals),
            schema_version=value["schema_version"],
        )


def load_decomposition(path: str | Path, expected_instruction: str | None = None) -> Decomposition:
    with Path(path).open("r", encoding="utf-8") as handle:
        return Decomposition.from_dict(json.load(handle), expected_instruction=expected_instruction)
