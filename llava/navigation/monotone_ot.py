"""Monotonic entropic transport for weak action-to-subgoal alignment."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np


@dataclass(frozen=True)
class MonotoneOTResult:
    """Posterior marginals for a contiguous, ordered subgoal alignment."""

    assignment: np.ndarray
    posterior: np.ndarray
    boundary_after: np.ndarray
    completion_targets: np.ndarray
    normalized_entropy: np.ndarray


def action_family(action_id: int) -> str | None:
    """Map the OpenFly action vocabulary to coarse motion families."""
    if action_id in (1, 8, 9):
        return "forward"
    return {
        2: "turn_left",
        3: "turn_right",
        4: "up",
        5: "down",
        6: "left",
        7: "right",
    }.get(action_id)


def subgoal_action_family(action: str) -> str | None:
    """Extract only explicit motion cues; leave vague action text unpenalized."""
    text = re.sub(r"[^a-z0-9]+", " ", action.lower()).strip()
    if re.search(r"\b(left|counterclockwise|counter clockwise)\b", text):
        return "turn_left" if re.search(r"\b(turn|rotate|face|heading|yaw)\b", text) else "left"
    if re.search(r"\b(right|clockwise)\b", text):
        return "turn_right" if re.search(r"\b(turn|rotate|face|heading|yaw)\b", text) else "right"
    if re.search(r"\b(up|ascend|climb|rise)\b", text):
        return "up"
    if re.search(r"\b(down|descend|lower)\b", text):
        return "down"
    if re.search(r"\b(forward|straight|ahead|advance)\b", text):
        return "forward"
    return None


def build_alignment_cost(
    visual_scores: np.ndarray,
    action_ids: list[int] | np.ndarray,
    subgoal_actions: list[str],
    *,
    action_weight: float = 0.15,
) -> np.ndarray:
    """Combine per-frame SigLIP scores with weak action-family compatibility."""
    scores = np.asarray(visual_scores, dtype=np.float64)
    actions = np.asarray(action_ids, dtype=np.int64)
    if scores.ndim != 2 or scores.shape != (len(actions), len(subgoal_actions)):
        raise ValueError("visual_scores must have shape [num_steps, num_subgoals]")
    if not np.isfinite(scores).all() or not 0 <= action_weight:
        raise ValueError("alignment inputs and action_weight must be finite and nonnegative")
    # Per-row centering removes image-dependent baseline similarity while
    # retaining which subgoal best explains the current visual observation.
    visual_cost = scores.max(axis=1, keepdims=True) - scores
    cost = visual_cost
    for subgoal_index, action_text in enumerate(subgoal_actions):
        target_family = subgoal_action_family(action_text)
        if target_family is None:
            continue
        for step_index, action_id in enumerate(actions):
            observed_family = action_family(int(action_id))
            if observed_family is not None and observed_family != target_family:
                cost[step_index, subgoal_index] += action_weight
    return cost


def monotone_entropic_transport(
    cost: np.ndarray,
    duration_budgets: list[int] | np.ndarray,
    *,
    temperature: float = 0.2,
    duration_weight: float = 0.2,
    positive_window: int = 2,
) -> MonotoneOTResult:
    """Compute soft alignment marginals over monotonic stay/advance paths.

    Every time step is assigned to exactly one ordered subgoal; each subgoal
    occupies a non-empty contiguous segment. Segment durations remain free,
    with a soft boundary prior derived from the decomposition's max-step
    budgets. ``boundary_after[t, k]`` is the posterior that subgoal k ends
    after transition t. ``completion_targets`` gives the posterior mass that
    the active subgoal ends within the next ``positive_window`` transitions.
    """
    cost = np.asarray(cost, dtype=np.float64)
    budgets = np.asarray(duration_budgets, dtype=np.float64)
    if cost.ndim != 2 or not np.isfinite(cost).all():
        raise ValueError("cost must be a finite [num_steps, num_subgoals] matrix")
    num_steps, num_subgoals = cost.shape
    if num_steps <= 0 or num_subgoals <= 0 or num_steps < num_subgoals:
        raise ValueError("monotone alignment requires num_steps >= num_subgoals > 0")
    if budgets.shape != (num_subgoals,) or not np.isfinite(budgets).all() or (budgets <= 0).any():
        raise ValueError("duration_budgets must contain one positive finite value per subgoal")
    if (
        not math.isfinite(temperature)
        or not math.isfinite(duration_weight)
        or temperature <= 0
        or duration_weight < 0
        or positive_window <= 0
    ):
        raise ValueError("temperature/positive_window must be positive and duration_weight nonnegative")

    log_emission = -cost / temperature
    log_advance = np.zeros((num_steps, num_subgoals), dtype=np.float64)
    cumulative = np.cumsum(budgets) / budgets.sum()
    for step in range(1, num_steps):
        fraction = step / num_steps
        for subgoal_index in range(1, num_subgoals):
            difference = fraction - cumulative[subgoal_index - 1]
            log_advance[step, subgoal_index] = -duration_weight * difference**2 / temperature

    forward = np.full((num_steps, num_subgoals), -np.inf, dtype=np.float64)
    forward[0, 0] = log_emission[0, 0]
    for step in range(1, num_steps):
        for subgoal_index in range(num_subgoals):
            stay = forward[step - 1, subgoal_index]
            advance = (
                forward[step - 1, subgoal_index - 1] + log_advance[step, subgoal_index]
                if subgoal_index > 0
                else -np.inf
            )
            forward[step, subgoal_index] = log_emission[step, subgoal_index] + np.logaddexp(stay, advance)

    log_partition = float(forward[-1, -1])
    if not math.isfinite(log_partition):
        raise ValueError("no valid monotone alignment path for this episode")

    backward = np.full((num_steps, num_subgoals), -np.inf, dtype=np.float64)
    backward[-1, -1] = 0.0
    for step in range(num_steps - 2, -1, -1):
        for subgoal_index in range(num_subgoals):
            stay = log_emission[step + 1, subgoal_index] + backward[step + 1, subgoal_index]
            advance = (
                log_advance[step + 1, subgoal_index + 1]
                + log_emission[step + 1, subgoal_index + 1]
                + backward[step + 1, subgoal_index + 1]
                if subgoal_index + 1 < num_subgoals
                else -np.inf
            )
            backward[step, subgoal_index] = np.logaddexp(stay, advance)

    posterior = np.exp(forward + backward - log_partition)
    posterior /= posterior.sum(axis=1, keepdims=True).clip(min=1e-12)

    # Use a maximum-probability path for the exported discrete subgoal IDs.
    # Independent per-frame posterior argmax can spuriously move backward.
    best_path = np.full((num_steps, num_subgoals), -np.inf, dtype=np.float64)
    came_from_advance = np.zeros((num_steps, num_subgoals), dtype=np.bool_)
    best_path[0, 0] = log_emission[0, 0]
    for step in range(1, num_steps):
        for subgoal_index in range(num_subgoals):
            stay = best_path[step - 1, subgoal_index]
            advance = (
                best_path[step - 1, subgoal_index - 1] + log_advance[step, subgoal_index]
                if subgoal_index > 0
                else -np.inf
            )
            came_from_advance[step, subgoal_index] = advance > stay
            best_path[step, subgoal_index] = log_emission[step, subgoal_index] + max(stay, advance)
    assignment = np.empty(num_steps, dtype=np.int64)
    subgoal_index = num_subgoals - 1
    for step in range(num_steps - 1, -1, -1):
        assignment[step] = subgoal_index
        if step > 0 and came_from_advance[step, subgoal_index]:
            subgoal_index -= 1

    boundary_after = np.zeros((num_steps, num_subgoals), dtype=np.float64)
    for step in range(num_steps - 1):
        for subgoal_index in range(num_subgoals - 1):
            log_probability = (
                forward[step, subgoal_index]
                + log_advance[step + 1, subgoal_index + 1]
                + log_emission[step + 1, subgoal_index + 1]
                + backward[step + 1, subgoal_index + 1]
                - log_partition
            )
            boundary_after[step, subgoal_index] = math.exp(log_probability)
    boundary_after[-1, -1] = 1.0

    completion_targets = np.zeros((num_steps, num_subgoals), dtype=np.float64)
    for step in range(num_steps):
        end = min(num_steps, step + positive_window)
        completion_targets[step] = boundary_after[step:end].sum(axis=0).clip(0.0, 1.0)
    entropy = -(posterior * np.log(posterior.clip(min=1e-12))).sum(axis=1)
    normalized_entropy = entropy / math.log(num_subgoals) if num_subgoals > 1 else np.zeros(num_steps)
    return MonotoneOTResult(
        assignment=assignment,
        posterior=posterior.astype(np.float32),
        boundary_after=boundary_after.astype(np.float32),
        completion_targets=completion_targets.astype(np.float32),
        normalized_entropy=normalized_entropy.astype(np.float32),
    )
