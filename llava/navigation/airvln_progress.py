"""Episode-level evaluation recovery, with explicit coverage and provenance."""

import hashlib
import json
import math
import traceback
from pathlib import Path

from .airvln_observations import AirVLNEnvironmentError


METRICS = {
    "success": "success_rate",
    "oracle_success": "oracle_success_rate",
    "distance_to_goal": "mean_navigation_error",
    "ndtw": "mean_ndtw",
    "sdtw": "mean_sdtw",
    "path_length": "mean_path_length",
}
COMPATIBLE_KEYS = (
    "workspace",
    "split",
    "episodes",
    "instruction_mode",
    "max_steps",
    "max_decisions",
    "max_stalled_stops",
    "rgb_order",
    "history_mode",
    "seed",
    "stop_on_final_entry",
)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checkpoint_digest(root):
    """Hash inference artifacts, excluding optimizer/RNG state and logs."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(
            ("optimizer", "scheduler", "rng_state", "trainer_state", "training_args")
        ):
            continue
        if path.suffix not in (".json", ".bin", ".safetensors", ".pth", ".model"):
            continue
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_completed(source, metadata, episodes):
    """Import completed tasks only; a final interrupted JSONL write is ignored."""
    source = Path(source).expanduser().resolve()
    previous = json.loads((source / "config.json").read_text())
    keys = list(COMPATIBLE_KEYS)
    if metadata["instruction_mode"] == "subgoals":
        keys += [
            "decompositions",
            "completion_checkpoint",
            "completion_method",
            "threshold",
            "confirmation_frames",
            "min_steps",
        ]
    for key in keys:
        if previous.get(key) != metadata.get(key):
            raise ValueError(
                f"Cannot resume evaluation: {key} differs ({previous.get(key)!r} vs {metadata.get(key)!r})"
            )
    for key in ("episodes_sha256", "decompositions_sha256", "completion_sha256", "model_resources"):
        if key in previous and previous[key] != metadata.get(key):
            raise ValueError(f"Cannot resume evaluation: {key} differs")
    old_digest = previous.get("checkpoint_sha256")
    if old_digest is None and previous["checkpoint"] != metadata["checkpoint"]:
        old_path = Path(previous["checkpoint"])
        if not old_path.is_dir():
            raise ValueError(
                "Cannot verify relocated legacy checkpoint: keep its original path available for validation"
            )
        old_digest = checkpoint_digest(old_path)
    if old_digest is not None and old_digest != metadata["checkpoint_sha256"]:
        raise ValueError("Cannot resume evaluation: checkpoint contents differ")
    expected = {str(episode["episode_id"]): episode for episode in episodes}
    records, seen = [], set()
    with (source / "samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise ValueError("Corrupt completed sample inside samples.jsonl") from None
            eid = str(result["episode_id"])
            if eid in seen or eid not in expected:
                raise ValueError(f"Unexpected or duplicate completed episode: {eid}")
            episode = expected[eid]
            if (
                result["scene_id"] != episode["scene_id"]
                or result["instruction"] != episode["instruction"]["instruction_text"]
            ):
                raise ValueError(f"Completed episode does not match selected data: {eid}")
            if any(not isinstance(result.get(key), (int, float)) or not math.isfinite(result[key]) for key in METRICS):
                raise ValueError(f"Invalid completed metrics for {eid}")
            if any(not 0 <= result[key] <= 1 for key in ("success", "oracle_success", "ndtw", "sdtw")):
                raise ValueError(f"Invalid completed success/DTW metrics for {eid}")
            seen.add(eid)
            records.append(result)
    return records


class EvaluationProgress:
    def __init__(self, output, metadata, episodes, records=()):
        self.output = Path(output)
        self.metadata = metadata
        self.episodes = episodes
        self.records = list(records)
        self.completed = {str(record["episode_id"]) for record in self.records}
        self.failed = []
        self.attempt_errors = 0
        self.resumed_episodes = len(self.records)
        with (self.output / "samples.jsonl").open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record, allow_nan=False) + "\n")

    def summary(self, error=None):
        expected = len(self.episodes)
        result = {
            "status": "complete" if len(self.records) == expected and error is None else "partial",
            "expected_episodes": expected,
            "evaluated_episodes": len(self.records),
            "resumed_episodes": self.resumed_episodes,
            "pending_episodes": expected - len(self.records),
            "failed_episodes": len(self.failed),
            "failed_episode_ids": self.failed,
            "attempted_episodes": len(self.records) + len(self.failed),
            "unattempted_episodes": expected - len(self.records) - len(self.failed),
            "attempt_errors": self.attempt_errors,
            "metrics_scope": "completed_episodes",
            "coverage": len(self.records) / expected if expected else 0,
            "error": error
            or (
                f"Simulator retries exhausted for {len(self.failed)} episodes; see failures.jsonl"
                if self.failed
                else None
            ),
            "config": self.metadata,
        }
        for source, target in METRICS.items():
            result[target] = (
                sum(record[source] for record in self.records) / len(self.records) if self.records else None
            )
        result["success_rate_over_expected"] = (
            sum(record["success"] for record in self.records) / expected if expected else None
        )
        return result

    def save_summary(self, error=None):
        result = self.summary(error)
        path = self.output / "summary.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
        return result

    def run(self, environment_factory, evaluate, *, retries=1, max_consecutive_errors=0):
        """Rebuild scenes after simulator errors; never retry policy exceptions."""
        if retries < 0 or max_consecutive_errors < 0:
            raise ValueError("Retries and consecutive-error limit must be nonnegative")
        environment = None
        consecutive_errors = 0

        def close_environment():
            nonlocal environment
            if environment is not None:
                try:
                    environment.close()
                except Exception:
                    # Do not mask the original exception or an interruption.
                    traceback.print_exc()
                finally:
                    environment = None

        try:
            for index, episode in enumerate(self.episodes, start=1):
                eid = str(episode["episode_id"])
                if eid in self.completed:
                    continue
                for attempt in range(1, retries + 2):
                    print(
                        f"[{index}/{len(self.episodes)}] scene={episode['scene_id']} episode={eid} attempt={attempt}",
                        flush=True,
                    )
                    try:
                        if environment is None:
                            environment = environment_factory()
                        result = evaluate(environment, episode, attempt)
                        if any(
                            not isinstance(result.get(key), (int, float)) or not math.isfinite(result[key])
                            for key in METRICS
                        ):
                            raise AirVLNEnvironmentError(
                                "Invalid episode metrics", {"reason": "invalid_episode_metrics"}
                            )
                        try:
                            serialized = json.dumps(result, allow_nan=False)
                        except ValueError as error:
                            raise AirVLNEnvironmentError(
                                f"Invalid episode result: {error}", {"reason": "invalid_episode_result"}
                            ) from error
                    except AirVLNEnvironmentError as error:
                        self.attempt_errors += 1
                        failure = {
                            "episode_id": eid,
                            "scene_id": episode["scene_id"],
                            "attempt": attempt,
                            "retry_exhausted": attempt == retries + 1,
                            "error": str(error),
                            "details": error.details,
                            "traceback": traceback.format_exc(),
                        }
                        with (self.output / "failures.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(failure, allow_nan=False) + "\n")
                        print(f"Simulator error: {error}", flush=True)
                        close_environment()
                        if attempt == retries + 1:
                            self.failed.append(eid)
                            consecutive_errors += 1
                            self.save_summary()
                            print(f"Skipping episode {eid} after {attempt} failed attempt(s)", flush=True)
                        continue
                    # Write before recording completion so disk failures cannot
                    # count an unpersisted episode as successfully evaluated.
                    with (self.output / "samples.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(serialized + "\n")
                    self.records.append(result)
                    self.completed.add(eid)
                    consecutive_errors = 0
                    self.save_summary()
                    print(
                        f"SR={result['success']:.0f} NE={result['distance_to_goal']:.2f} "
                        f"native_steps={result['native_steps']} stop={result['stop_reason']}",
                        flush=True,
                    )
                    break
                if max_consecutive_errors and consecutive_errors >= max_consecutive_errors:
                    raise AirVLNEnvironmentError(f"Stopped after {consecutive_errors} consecutive episode failures")
        finally:
            close_environment()
