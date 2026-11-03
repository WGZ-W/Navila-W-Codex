"""Reuse AirVLN's action executor and metrics without its Seq2Seq trainer."""

from __future__ import annotations

import copy
import importlib
import sys
import time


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

        def _changeEnv(self, need_change=True):
            scenes = [self.batch[0]["scene_id"]]
            if not need_change and scenes == self.last_scene_id_list:
                return
            self.close()
            self.machines_info = copy.deepcopy(args.machines_info)
            self.machines_info[0]["open_scenes"] = scenes
            self.simulator_tool = native.AirVLNSimulatorClientTool(self.machines_info)
            # Fail visibly on RPC errors instead of retrying scene startup forever.
            self.simulator_tool.run_call()
            self.last_scene_id_list = scenes

        def reset_to_this_pose(self, poses):
            if not self.simulator_tool.setPoses(poses=poses):
                raise RuntimeError("AirVLN failed to set camera poses")

        def _observe(self):
            if frame_timeout > 0:
                time.sleep(0.1)  # Let a newly applied pose reach the renderer.
            observations = self.get_obs()
            # get_obs may detect a collision; refresh terminal success afterwards.
            self.update_measurements()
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
            }
            return observations[0][0], bool(state.is_end), info

        def update_measurements(self):
            if track_metrics:
                super().update_measurements()

        def _getStates(self):
            if frame_timeout <= 0:
                return super()._getStates()
            import numpy as np

            deadline = time.monotonic() + frame_timeout
            while True:
                responses = self.simulator_tool.getImageResponses(get_rgb=True, get_depth=True)
                if responses is not None:
                    rgb, depth = responses[0][0]
                    rgb, depth = np.asarray(rgb), np.asarray(depth)
                    if (
                        rgb.ndim == 3
                        and rgb.shape[-1] == 3
                        and rgb.dtype == np.uint8
                        and rgb.any()
                        and depth.size
                        and np.isfinite(depth).all()
                    ):
                        state = self.sim_states[0]
                        # Match native AirVLN's depth criterion, but only after
                        # a valid RGB/depth observation is available.
                        if detect_collisions and (depth < 0.004).mean() > 0.1:
                            state.is_collisioned = state.is_end = True
                        return [(rgb, depth, state)]
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for a nonblack AirVLN RGB frame; no policy action was taken")
                time.sleep(0.2)

        def reset_episode(self, episode):
            self.batch = [copy.deepcopy(episode)]
            self.batch[0]["instruction"]["instruction_tokens"] = [1]
            self.VectorEnvUtil.set_batch(self.batch)
            self.changeToNewEpisodes()
            return self._observe()

        def step(self, action):
            self.makeActions([action])
            return self._observe()

        def finish_episode(self):
            self.sim_states[0].is_end = True
            return self._observe()[2]

        def close(self):
            if self.simulator_tool is not None:
                try:
                    self.simulator_tool.closeScenes()
                finally:
                    self.simulator_tool = None

    return Environment()
