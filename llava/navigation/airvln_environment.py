"""Reuse AirVLN's action executor and metrics without its Seq2Seq trainer."""

from __future__ import annotations

import copy
import importlib
import math
import sys
import time

from .airvln_observations import (
    AirVLNEnvironmentError,
    AirVLNObservationError,
    ObservationDiagnostics,
    inspect_frame,
)


def create_environment(
    airvln_root,
    workspace,
    output,
    split,
    max_steps,
    port,
    frame_timeout=0.0,
    track_metrics=True,
    detect_collisions=True,
    require_depth=True,
    observation_diagnostics=None,
):
    # AirVLN's legacy modules parse argv at import time. Supply only their own
    # flags, then redirect logs before importing the environment. No subprocess
    # workers are needed for the one-episode baseline.
    sys.path.insert(0, str(airvln_root))
    original_argv = sys.argv
    sys.argv = [
        str(airvln_root / "src/vlnce_src/train.py"),
        "--run_type",
        "eval",
        "--collect_type",
        "TF",
        "--batchSize",
        "1",
        "--project_prefix",
        str(workspace),
        "--EVAL_DATASET",
        split,
        "--maxAction",
        str(max_steps),
        "--simulator_tool_port",
        str(port),
    ]
    try:
        args = importlib.import_module("src.common.param").args
        args.logger_file_name = str(output / "airvln.log")
        native = importlib.import_module("src.vlnce_src.env")
        vector = importlib.import_module("utils.env_vector")
        sensors = importlib.import_module("utils.env_utils")
    finally:
        sys.argv = original_argv
    observation_diagnostics = observation_diagnostics or ObservationDiagnostics(output)

    class SynchronousSensors:
        def __init__(self):
            self.env = sensors.ENV(load_scenes=[])

        def set_batch(self, batch):
            self.batch = batch
            self.env.set_batch(batch)

        def get_obs(self, obs_states):
            self.obs_states = obs_states
            observations, states = [], []
            for index, (_, _, state) in enumerate(obs_states):
                (teacher, done, progress), state = self.env.get_obs_at(index, state)
                observations.append(vector.VectorEnvUtil._format_obs_at(self, index, teacher, done, progress))
                states.append(state)
            return observations, states

        def close(self):
            pass

    class Environment(native.AirVLNENV):
        def __init__(self):
            # Avoid dataset tokenization, LMDB creation, shuffling and the
            # legacy minibatch iterator (which can omit the final episode).
            self.batch_size = 1
            self.split = split
            self.batch = None
            self.last_scene_id_list = []
            self.sim_states = [None]
            self.VectorEnvUtil = SynchronousSensors()
            self.simulator_tool = None
            self._last_valid_rgb = None
            self.require_depth = require_depth
            self._last_action = None
            self._phase = "reset"
            self._frame_details = {}

        def _context(self):
            state = self.sim_states[0]
            position = getattr(getattr(state, "pose", None), "position", None)
            return {
                "episode_id": str(self.batch[0]["episode_id"]) if self.batch else None,
                "scene_id": self.batch[0]["scene_id"] if self.batch else None,
                "phase": self._phase,
                "native_step": int(getattr(state, "step", 0)),
                "last_action": self._last_action,
                "action_attempted": self._phase == "after_action",
                "position": (
                    [float(getattr(position, name)) for name in ("x_val", "y_val", "z_val")]
                    if position is not None
                    else None
                ),
            }

        def _simulator_error(self, stage, error):
            details = observation_diagnostics.record({**self._context(), "stage": stage, "error": str(error)})
            return AirVLNEnvironmentError(f"AirVLN {stage} failed: {error}", details)

        def _changeEnv(self, need_change=True):
            scenes = [self.batch[0]["scene_id"]]
            if self.simulator_tool is not None and not need_change and scenes == self.last_scene_id_list:
                return
            try:
                self.close()
                self.machines_info = copy.deepcopy(args.machines_info)
                self.machines_info[0]["open_scenes"] = scenes
                self.simulator_tool = native.AirVLNSimulatorClientTool(self.machines_info)
                # Bound each image RPC as well as the outer frame retry loop.
                self.simulator_tool.run_call(
                    airsim_timeout=max(1, math.ceil(frame_timeout)) if frame_timeout > 0 else 60
                )
            except Exception as error:
                raise self._simulator_error("scene_startup", error) from error
            self.last_scene_id_list = scenes

        def reset_to_this_pose(self, poses):
            try:
                if not self.simulator_tool.setPoses(poses=poses):
                    raise RuntimeError("pose RPC returned false")
            except Exception as error:
                raise self._simulator_error("set_pose", error) from error

        def _observe(self):
            if frame_timeout > 0:
                time.sleep(0.1)  # Let a newly applied pose reach the renderer.
            try:
                observations = self.get_obs()
                # get_obs may detect a collision; refresh terminal success afterwards.
                self.update_measurements()
                observation = observations[0][0]
                observation["rgb_valid"] = self._frame_details.get("rgb_valid", True)
                observation["terminal_rgb_fallback"] = self._frame_details.get("terminal_rgb_fallback", False)
                return observation, bool(self.sim_states[0].is_end), self._info()
            except (ValueError, TypeError, KeyError, IndexError) as error:
                raise self._simulator_error("observation", error) from error

        def _info(self):
            state = self.sim_states[0]
            info = {
                "distance_to_goal": float(state.DistanceToGoal["_metric"]),
                "success": float(state.Success["_metric"]),
                "oracle_success": float(state.OracleSuccess["_metric"]),
                "ndtw": float(state.NDTW["_metric"]),
                "sdtw": float(state.SDTW["_metric"]),
                "path_length": float(state.PathLength["_metric"]),
                "steps_taken": float(state.StepsTaken["_metric"]),
                "done": bool(state.is_end),
                "is_collisioned": bool(state.is_collisioned),
                "trajectory": state.trajectory,
                "success_distance": state.SUCCESS_DISTANCE,
                "observation_rgb_valid": self._frame_details.get("rgb_valid", True),
                "terminal_rgb_fallback": self._frame_details.get("terminal_rgb_fallback", False),
                "initial_collision": bool(state.is_collisioned and self._last_action is None),
            }
            return info

        def update_measurements(self):
            if track_metrics:
                super().update_measurements()

        def _getStates(self):
            if frame_timeout <= 0:
                return super()._getStates()
            import numpy as np

            deadline = time.monotonic() + frame_timeout
            started = time.monotonic()
            attempts = 0
            rgb = depth = None
            details = {}
            collision_frames = 0
            while True:
                attempts += 1
                try:
                    responses = self.simulator_tool.getImageResponses(
                        get_rgb=True,
                        get_depth=self.require_depth,
                        max_attempts=1,
                        allow_constant_depth=True,
                    )
                except Exception as error:
                    responses = None
                    details = {"response_error": str(error)}
                if responses is None:
                    details = {"reason": "no_sensor_response", "response_error": details.get("response_error")}
                    rgb = depth = None
                    collision_frames = 0
                else:
                    try:
                        rgb, depth = responses[0][0]
                        rgb, depth, details = inspect_frame(rgb, depth)
                    except (IndexError, TypeError, ValueError) as error:
                        details = {"reason": "malformed_response", "response_error": str(error)}
                        rgb = depth = None
                        collision_frames = 0
                    else:
                        state = self.sim_states[0]
                        collision = (
                            detect_collisions and details["depth_valid"] and details["near_depth_fraction"] > 0.1
                        )
                        # A blank reset frame is not collision evidence. After a
                        # real movement, require repeated depth evidence before
                        # ending with invalid RGB; never feed it to the policy.
                        collision_frames = collision_frames + 1 if collision else 0
                        terminal_bad_rgb = (
                            collision
                            and not details["rgb_valid"]
                            and collision_frames >= 2
                            and self._phase == "after_action"
                            and self._last_action not in (None, 0)
                            and self._last_valid_rgb is not None
                        )
                        depth_ok = details["depth_valid"] or not self.require_depth
                        if (details["rgb_valid"] and depth_ok) or terminal_bad_rgb:
                            if collision:
                                state.is_collisioned = state.is_end = True
                            if details["rgb_valid"]:
                                self._last_valid_rgb = rgb.copy()
                            elif not (rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8 and rgb.size):
                                rgb = self._last_valid_rgb.copy()
                                details["terminal_rgb_fallback"] = True
                            self._frame_details = details
                            if collision and (terminal_bad_rgb or self._last_action is None):
                                observation_diagnostics.record(
                                    {
                                        **self._context(),
                                        **details,
                                        "reason": "terminal_depth_collision",
                                        "initial_collision": self._last_action is None,
                                    },
                                    rgb,
                                    depth,
                                )
                            return [(rgb, depth, state)]
                        details["reason"] = (
                            "invalid_rgb_or_depth" if self.require_depth else "invalid_rgb"
                        )
                if time.monotonic() >= deadline:
                    details = observation_diagnostics.record(
                        {
                            **self._context(),
                            **details,
                            "attempts": attempts,
                            "elapsed_seconds": time.monotonic() - started,
                        },
                        rgb,
                        depth,
                    )
                    raise AirVLNObservationError(
                        f"AirVLN observation timed out during {self._phase}; last_action={self._last_action}; "
                        f"reason={details['reason']}. An attempted action may already have changed the pose.",
                        details,
                    )
                time.sleep(0.2)

        def reset_episode(self, episode):
            self.batch = [copy.deepcopy(episode)]
            self._last_valid_rgb = self._last_action = None
            self.sim_states = [None]
            self._phase = "reset"
            self._frame_details = {}
            self.batch[0]["instruction"]["instruction_tokens"] = [1]
            self.VectorEnvUtil.set_batch(self.batch)
            try:
                self.changeToNewEpisodes()
            except AirVLNEnvironmentError:
                raise
            except Exception as error:
                raise self._simulator_error("reset", error) from error
            return self._observe()

        def step(self, action):
            self._last_action = int(action)
            self._phase = "after_action"
            try:
                self.makeActions([action])
            except AirVLNEnvironmentError:
                raise
            except Exception as error:
                raise self._simulator_error("action", error) from error
            return self._observe()

        def finish_episode(self):
            self.sim_states[0].is_end = True
            # The pose has not changed: re-reading sensors can fail a finished
            # episode and wastes a render/RPC. Only terminal metrics change.
            self.update_measurements()
            return self._info()

        def close(self):
            if self.simulator_tool is not None:
                try:
                    self.simulator_tool.closeScenes()
                finally:
                    self.simulator_tool = None
                    self.last_scene_id_list = []

    return Environment()
