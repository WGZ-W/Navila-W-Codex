"""Prompt construction shared by training and online evaluation."""

from __future__ import annotations

from collections.abc import Sequence

from .schemas import Subgoal


def build_subgoal_instruction(subgoal: Subgoal, completed: Sequence[str] = ()) -> str:
    completed_summary = "; ".join(completed[-3:]) if completed else "none"
    return (
        f"{subgoal.action} {subgoal.landmark}. "
        f"Completion condition: {subgoal.termination}. "
        f"Earlier task context: {completed_summary}"
    )
