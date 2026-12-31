"""Read-only NaVILA policy adapter for AirVLN's native primitive actions."""

from __future__ import annotations

import json
import re
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .airvln_observations import AirVLNObservationError
from .prompting import build_subgoal_instruction
from .schemas import load_decomposition


class RecentHistorySelector:
    """Same causal recent-frame policy used by full-instruction AirVLN training."""

    def __init__(self, capacity=4):
        self.capacity = capacity
        self.reset("")

    def reset(self, instruction):
        self.frames = deque(maxlen=self.capacity)

    def update(self, image, step):
        self.frames.append(image.copy())

    def get_memory(self):
        return list(self.frames), [True] * len(self.frames) + [False] * (self.capacity - len(self.frames))


def expand_action(action_id: int) -> tuple[int, ...]:
    """Keep AirVLN IDs 0..7; expand long-forward classes into 5 m primitives."""
    if isinstance(action_id, bool) or not isinstance(action_id, int) or not 0 <= action_id <= 9:
        raise ValueError(f"Invalid NaVILA action ID: {action_id!r}")
    return (1,) * (action_id - 6) if action_id in (8, 9) else (action_id,)


def read_episodes(workspace: Path, split: str, limit: int = -1, dataset: str = "aerialvln") -> list[dict]:
    if split not in {"train", "val_seen", "val_unseen", "test"}:
        raise ValueError(f"Unsupported AirVLN split: {split}")
    if dataset not in {"aerialvln", "aerialvln-s"}:
        raise ValueError(f"Unsupported AirVLN dataset: {dataset}")
    if limit != -1 and limit <= 0:
        raise ValueError("Episode limit must be -1 or positive")
    with (workspace / "DATA/data" / dataset / f"{split}.json").open(encoding="utf-8") as handle:
        episodes = json.load(handle)["episodes"]
    if not episodes:
        raise ValueError("AirVLN split is empty")
    if limit > 0:
        episodes = episodes[:limit]
    seen = set()
    for item in episodes:
        episode_id = str(item["episode_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", episode_id) or episode_id in seen:
            raise ValueError(f"Unsafe or duplicate episode ID: {episode_id}")
        seen.add(episode_id)
        if not item["instruction"]["instruction_text"].strip():
            raise ValueError(f"Missing instruction: {episode_id}")
        if not item["reference_path"] or not item["goals"]:
            raise ValueError(f"Missing reference/goal: {episode_id}")
    # Preserve deterministic dataset selection and group by scene for simulator reuse.
    return sorted(episodes, key=lambda item: int(item["scene_id"]))


def episode_decomposition(root: Path, episode: dict):
    path = root / f"{episode['episode_id']}.json"
    result = load_decomposition(path, expected_instruction=episode["instruction"]["instruction_text"])
    if result.episode_id != str(episode["episode_id"]):
        raise ValueError(f"Decomposition episode ID mismatch: {path}")
    return result


def image_from_observation(observation: dict, rgb_order: str) -> Image.Image:
    rgb = np.asarray(observation.get("rgb"))
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise AirVLNObservationError(
            f"Expected nonempty uint8 HWC RGB image, got {rgb.shape} {rgb.dtype}",
            {"reason": "invalid_rgb", "rgb_shape": list(rgb.shape), "rgb_dtype": str(rgb.dtype)},
        )
    if rgb_order == "BGR":
        rgb = rgb[:, :, ::-1].copy()
    elif rgb_order != "RGB":
        raise ValueError("rgb_order must be RGB or BGR")
    return Image.fromarray(rgb).convert("RGB")


@torch.inference_mode()
def evaluate_episode(
    environment,
    policy,
    controller,
    scorer,
    selector,
    episode,
    decomposition,
    *,
    max_steps=500,
    max_decisions=500,
    max_stalled_stops=3,
    rgb_order="RGB",
    stop_on_final_entry=False,
    on_event=None,
    diagnostics=None,
):
    """Observe completion only at new executed states and inspect every primitive.

    Macro actions are interrupted by collision/termination/primitive budgets.
    Neither policy nor classifier weights are updated. The environment supplies
    AirVLN's original pose conversion, collision handling and metrics.
    """
    if max_steps <= 0 or max_decisions <= 0 or max_stalled_stops <= 0:
        raise ValueError("Step and decision budgets must be positive")
    hierarchical = decomposition is not None
    if hierarchical:
        controller.reset()
    elif stop_on_final_entry:
        raise ValueError("Final-entry stopping requires a decomposition")
    index = 0
    completed = []
    transitions = []
    policy_actions = []
    native_actions = []
    queue = deque()
    hierarchical_finished = False
    stop_reason = None
    initial_instruction = (
        build_subgoal_instruction(decomposition.subgoals[0])
        if hierarchical
        else episode["instruction"]["instruction_text"]
    )
    if selector is not None:
        selector.reset(initial_instruction)
    last_memory_step = -1
    last_completion_step = -1
    subgoal_start_step = 0
    stalled_stops = 0
    suppressed_stops = 0
    observation, done, info = environment.reset_episode(episode)
    if diagnostics is not None:
        diagnostics.observe(
            episode["episode_id"], 0, observation, image_from_observation(observation, rgb_order), rgb_order
        )

    def emit(event):
        if on_event is not None:
            on_event(event)

    while not done and len(native_actions) < max_steps:
        image = image_from_observation(observation, rgb_order)
        if selector is not None and last_memory_step != len(native_actions) and queue:
            selector.update(image, len(native_actions))
            last_memory_step = len(native_actions)
        if not queue:
            is_final = hierarchical and index == len(decomposition.subgoals) - 1
            if stop_on_final_entry and is_final:
                queue.append(0)
                stop_reason = "final_subgoal_entry"
            elif len(policy_actions) >= max_decisions:
                stop_reason = "decision_limit"
                break
            else:
                current = decomposition.subgoals[index] if hierarchical else None
                instruction = build_subgoal_instruction(current, completed) if hierarchical else initial_instruction
                history, mask = selector.get_memory() if selector is not None else ([], None)
                capture = (
                    diagnostics.capture(
                        policy,
                        episode_id=episode["episode_id"],
                        native_step=len(native_actions),
                        decision_index=len(policy_actions),
                        instruction=instruction,
                        history=history,
                        mask=mask,
                    )
                    if diagnostics is not None
                    else nullcontext()
                )
                with capture:
                    action_id = int(
                        policy.predict_action(
                            image=image,
                            instruction=instruction,
                            history_images=history,
                            history_valid_mask=mask,
                            return_action_id=True,
                        )
                    )
                primitives = expand_action(action_id)
                policy_actions.append(action_id)
                if selector is not None and last_memory_step != len(native_actions):
                    selector.update(image, len(native_actions))
                    last_memory_step = len(native_actions)
                decision = None
                current_score = next_score = None
                elapsed_steps = len(native_actions) - subgoal_start_step
                if hierarchical and last_completion_step != len(native_actions):
                    next_goal = None if is_final else decomposition.subgoals[index + 1]
                    current_score, next_score = scorer.score(image, current, next_goal)
                    decision = controller.observe(
                        score_current=current_score,
                        score_next=next_score,
                        action_id=action_id,
                        is_final=is_final,
                        max_steps=current.max_steps,
                        elapsed_steps=elapsed_steps,
                    )
                    last_completion_step = len(native_actions)
                emit(
                    {
                        "kind": "decision",
                        "native_step": len(native_actions),
                        "subgoal_index": index,
                        "action_id": action_id,
                        "score_current": current_score,
                        "score_next": next_score,
                        "completion_observed": decision is not None,
                        "elapsed_native_steps": elapsed_steps if hierarchical else None,
                        "probability": decision.probability if decision is not None else None,
                        "confirmed": decision.confirmed if decision is not None else False,
                        "timed_out": decision.timed_out if decision is not None else False,
                    }
                )
                if decision is not None and elapsed_steps > 0 and (decision.confirmed or decision.timed_out):
                    transitions.append(
                        {
                            "subgoal_index": index,
                            "confirmed": decision.confirmed,
                            "timed_out": decision.timed_out,
                            "native_step": len(native_actions),
                        }
                    )
                    completed.append(f"{current.action} {current.landmark}")
                    if is_final:
                        hierarchical_finished = True
                        stop_reason = "final_confirmed" if decision.confirmed else "final_timeout"
                        primitives = (0,)
                    else:
                        index += 1
                        subgoal_start_step = len(native_actions)
                        last_completion_step = -1
                        controller.reset()
                        if selector is not None:
                            selector.reset(build_subgoal_instruction(decomposition.subgoals[index], completed))
                            last_memory_step = -1
                        if stop_on_final_entry and index == len(decomposition.subgoals) - 1:
                            stop_reason = "final_subgoal_entry"
                            primitives = (0,)
                if primitives == (0,) and stop_reason is None:
                    if not hierarchical:
                        stop_reason = "model_stop"
                        queue.extend(primitives)
                        continue
                    # AirVLN STOP terminates immediately. Match the existing
                    # hierarchical policy's guard by holding position instead.
                    stalled_stops += 1
                    suppressed_stops += 1
                    emit(
                        {
                            "kind": "suppressed_stop",
                            "native_step": len(native_actions),
                            "consecutive_stops": stalled_stops,
                        }
                    )
                    if stalled_stops >= max_stalled_stops:
                        stop_reason = "stalled_stop"
                        break
                    continue
                queue.extend(primitives)
        native_action = queue.popleft()
        native_actions.append(native_action)
        emit({"kind": "primitive_attempt", "native_step": len(native_actions), "action_id": native_action})
        observation, done, info = environment.step(native_action)
        if diagnostics is not None:
            diagnostics.observe(
                episode["episode_id"],
                len(native_actions),
                observation,
                image_from_observation(observation, rgb_order),
                rgb_order,
            )
        stalled_stops = 0
        emit(
            {
                "kind": "primitive",
                "native_step": len(native_actions),
                "action_id": native_action,
                "done": done,
                "distance_to_goal": info["distance_to_goal"],
            }
        )

    if not done:
        stop_reason = stop_reason or "primitive_limit"
        info = environment.finish_episode()
    elif info.get("is_collisioned"):
        stop_reason = "collision"
    else:
        stop_reason = stop_reason or "environment_end"
    return {
        "episode_id": str(episode["episode_id"]),
        "scene_id": episode["scene_id"],
        "instruction": episode["instruction"]["instruction_text"],
        **info,
        "policy_actions": policy_actions,
        "native_actions": native_actions,
        "policy_decisions": len(policy_actions),
        "native_steps": len(native_actions),
        "stop_reason": stop_reason,
        "suppressed_stops": suppressed_stops,
        "instruction_mode": "subgoals" if hierarchical else "full",
        "subgoal_transitions": transitions,
        "completed_subgoals": completed,
        "final_subgoal_index": index if hierarchical else None,
        "hierarchical_finished": hierarchical_finished,
    }
