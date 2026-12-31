#!/usr/bin/env python3
"""Guard the host memory budget for a subgoal data build and all its workers."""

import os
import signal
import subprocess
import sys
from pathlib import Path


def memory_used_percent(meminfo="/proc/meminfo"):
    fields = {}
    for line in Path(meminfo).read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            fields[key] = int(value.split()[0])
    return 100 * (1 - fields["MemAvailable"] / fields["MemTotal"])


def stop_workers(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


def main(command):
    limit = float(os.environ.get("SUBGOAL_MEMORY_STOP_PERCENT", "65"))
    if not 0 < limit <= 70:
        raise ValueError("SUBGOAL_MEMORY_STOP_PERCENT must be in (0, 70]")
    used = memory_used_percent()
    print(f"Host memory used: {used:.1f}%; OT stop threshold: {limit:g}%", flush=True)
    if used >= limit:
        print("Host memory is above the start threshold. Free memory before building OT data.", file=sys.stderr)
        return 75

    process = subprocess.Popen(
        command, env={**os.environ, "SUBGOAL_MEMORY_GUARDED": "1"}, start_new_session=True
    )

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        while True:
            try:
                return process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                used = memory_used_percent()
                if used >= limit:
                    print(
                        f"Host memory reached {used:.1f}% (threshold {limit:g}%). Stopping OT workers.",
                        file=sys.stderr, flush=True,
                    )
                    return 75
    except KeyboardInterrupt:
        return 130
    finally:
        if process.poll() is None or process.returncode != 0:
            stop_workers(process)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
