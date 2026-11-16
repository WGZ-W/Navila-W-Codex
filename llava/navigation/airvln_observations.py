"""Validate AirVLN sensors and retain bounded diagnostics without loading a policy."""

import json
from pathlib import Path

import numpy as np


class AirVLNEnvironmentError(RuntimeError):
    """Recoverable simulator failure; model and programming errors are not retried."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


class AirVLNObservationError(AirVLNEnvironmentError):
    pass


def inspect_frame(rgb, depth):
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    rgb_shape_ok = rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.size > 0 and rgb.dtype == np.uint8
    depth_shape_ok = depth.ndim in (2, 3) and depth.size > 0 and (depth.ndim == 2 or depth.shape[-1] == 1)
    depth_numeric = np.issubdtype(depth.dtype, np.number)
    depth_valid = bool(
        depth_shape_ok and depth_numeric and np.isfinite(depth).all() and (depth >= 0).all() and (depth <= 1).all()
    )
    rgb_valid = bool(rgb_shape_ok and rgb.any())
    details = {
        "rgb_shape": list(rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "rgb_valid": rgb_valid,
        "rgb_nonzero_fraction": float(np.count_nonzero(rgb) / rgb.size) if rgb_shape_ok else None,
        "depth_shape": list(depth.shape),
        "depth_dtype": str(depth.dtype),
        "depth_valid": depth_valid,
        "depth_finite_fraction": float(np.isfinite(depth).mean()) if depth_numeric and depth.size else None,
        "depth_min": float(depth.min()) if depth_valid else None,
        "depth_max": float(depth.max()) if depth_valid else None,
        "near_depth_fraction": float((depth < 0.004).mean()) if depth_valid else None,
    }
    return rgb, depth, details


class ObservationDiagnostics:
    """One JSON event per terminal anomaly/error, with a run-wide image cap."""

    def __init__(self, output, max_snapshots=16):
        self.output = Path(output)
        self.max_snapshots = max_snapshots
        self.saved = 0

    def record(self, details, rgb=None, depth=None):
        details = dict(details)
        if self.saved < self.max_snapshots and (rgb is not None or depth is not None):
            arrays = {
                name: np.asarray(value)
                for name, value in (("rgb", rgb), ("depth", depth))
                if value is not None and np.asarray(value).dtype != object
            }
            if arrays:
                folder = self.output / "observation_errors"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"frame-{self.saved:04d}.npz"
                np.savez_compressed(path, **arrays)
                details["snapshot"] = str(path.relative_to(self.output))
                self.saved += 1
        with (self.output / "observation_errors.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(details, ensure_ascii=False, allow_nan=False) + "\n")
        return details
