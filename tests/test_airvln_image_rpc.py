"""Check native image retry bounds without importing AirSim or starting threads."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def image_rpc():
    path = Path(__file__).resolve().parents[1] / "AirVLN/airsim_plugin/AirVLNSimulatorClientTool.py"
    tree = ast.parse(path.read_text())
    method = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "getImageResponses"
    )

    class Thread:
        def __init__(self, func, args):
            self.func, self.args = func, args
            self.flag_ok = False
            self.result = None

        def setDaemon(self, value):
            pass

        def start(self):
            try:
                self.result = self.func(*self.args)
                self.flag_ok = True
            except Exception:
                pass

        def join(self):
            pass

        def get_result(self):
            return self.result

    namespace = {
        "np": np,
        "MyThread": Thread,
        "logger": SimpleNamespace(error=Mock()),
        "time": SimpleNamespace(sleep=lambda value: None),
        "args": SimpleNamespace(run_type="eval", Image_Height_DEPTH=2, Image_Width_DEPTH=2),
        "airsim": SimpleNamespace(
            VehicleClient=object,
            ImageRequest=lambda *args, **kwargs: object(),
            ImageType=SimpleNamespace(Scene=0, DepthVis=1, DepthPerspective=2),
            list_to_2d_float_array=lambda values, width, height: np.asarray(values).reshape(height, width),
        ),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["getImageResponses"]


@pytest.mark.parametrize("scene", [1, 10])
def test_native_rpc_retries_stop_at_configured_attempt_count(image_rpc, scene):
    request = Mock(side_effect=RuntimeError("RPC unavailable"))
    client = SimpleNamespace(
        airsim_clients=[[SimpleNamespace(simGetImages=request)]], machines_info=[{"open_scenes": [scene]}]
    )
    assert image_rpc(client, max_attempts=2) is None
    assert request.call_count == 2


@pytest.mark.parametrize("allow_constant", [False, True])
def test_constant_depth_can_be_validated_by_the_bridge_without_changing_legacy_default(image_rpc, allow_constant):
    response = SimpleNamespace(height=2, width=2, image_data_float=[0.0] * 4)
    request = Mock(return_value=[response])
    client = SimpleNamespace(
        airsim_clients=[[SimpleNamespace(simGetImages=request)]], machines_info=[{"open_scenes": [10]}]
    )
    images = image_rpc(client, get_rgb=False, max_attempts=1, allow_constant_depth=allow_constant)
    assert request.call_count == 1
    if allow_constant:
        assert images[0][0][1].shape == (2, 2, 1) and not images[0][0][1].any()
    else:
        assert images is None
