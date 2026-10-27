"""Opt-in, per-process CPU memory records without importing torch/TensorFlow."""

import atexit
import json
import math
import os
import resource
import threading
import time
import warnings
from pathlib import Path

import psutil


def memory_snapshot():
    process = psutil.Process()
    info = process.memory_info()
    result = {
        "rss_bytes": info.rss,
        "vms_bytes": info.vms,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "host_available_bytes": psutil.virtual_memory().available,
        "host_swap_used_bytes": psutil.swap_memory().used,
    }
    try:
        full = process.memory_full_info()
        for name in ("pss", "uss", "swap"):
            if hasattr(full, name):
                result[f"{name}_bytes"] = getattr(full, name)
    except (OSError, psutil.Error):
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            name, _, value = line.partition(":")
            if name in {"RssAnon", "RssFile", "RssShmem"}:
                result[f"{name}_bytes"] = int(value.split()[0]) * 1024
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                root = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                for name in ("current", "peak"):
                    path = root / f"memory.{name}"
                    if path.is_file():
                        result[f"cgroup_{name}_bytes"] = int(path.read_text().strip())
                break
    except (OSError, ValueError):
        pass
    return result


def payload_bytes(value):
    """Logical ndarray/tensor payload, not RSS or Python heap usage."""
    if isinstance(value, dict):
        return sum(payload_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(payload_bytes(item) for item in value)
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return value.numel() * value.element_size()
    return int(getattr(value, "nbytes", 0))


def model_memory_inventory(model):
    """Count parameter bytes by component/device without materializing copies."""
    components = {}
    for name, parameter in model.named_parameters():
        if name.startswith("base_model.model."):
            name = name[len("base_model.model.") :]
        key = f"{name.split('.', 1)[0]}:{parameter.device.type}"
        item = components.setdefault(key, {"parameter_bytes": 0, "trainable_bytes": 0})
        size = parameter.numel() * parameter.element_size()
        item["parameter_bytes"] += size
        if parameter.requires_grad:
            item["trainable_bytes"] += size
    return components


class MemoryRecorder:
    def __init__(self, directory, interval=5.0, background=True):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("OPENFLY_MEMORY_LOG_INTERVAL must be positive")
        root = Path(directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.rank = os.environ.get("RANK", "0")
        self.path = root / f"memory-rank{self.rank}-pid{self.pid}.jsonl"
        self.interval = interval
        self.started = time.monotonic()
        self.phase = "startup"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.warned = False
        if background:
            self.thread = threading.Thread(target=self._sample, daemon=True, name="cpu-memory-recorder")
            self.thread.start()
        atexit.register(self.close)

    def record(self, stage, **details):
        try:
            with self.lock:
                if stage != "sample":
                    self.phase = stage
                row = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "elapsed_seconds": round(time.monotonic() - self.started, 3),
                    "pid": self.pid,
                    "rank": self.rank,
                    "stage": stage,
                    "phase": self.phase,
                    **memory_snapshot(),
                    **details,
                }
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                return row
        except (OSError, psutil.Error) as error:
            if not self.warned:
                warnings.warn(f"CPU memory logging failed: {error}")
                self.warned = True
            return None

    def _sample(self):
        while not self.stop.wait(self.interval):
            self.record("sample")

    def close(self):
        if os.getpid() != self.pid:
            return  # An inherited recorder must not join the parent's thread after fork.
        if not self.stop.is_set():
            self.stop.set()
            if self.thread is not None and self.thread is not threading.current_thread():
                self.thread.join(timeout=1)


_recorder = None


def get_memory_recorder():
    global _recorder
    directory = os.environ.get("OPENFLY_MEMORY_LOG_DIR")
    if not directory:
        if _recorder is not None and _recorder.pid == os.getpid():
            _recorder.close()
            _recorder = None
        return None
    if _recorder is None or _recorder.pid != os.getpid() or _recorder.path.parent != Path(directory).expanduser():
        if _recorder is not None and _recorder.pid == os.getpid():
            _recorder.close()
        _recorder = MemoryRecorder(directory, interval=float(os.environ.get("OPENFLY_MEMORY_LOG_INTERVAL", "5")))
    return _recorder


def record_memory(stage, **details):
    recorder = get_memory_recorder()
    return recorder.record(stage, **details) if recorder is not None else None
