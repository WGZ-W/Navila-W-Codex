#!/usr/bin/env python3
"""Generate and verify Qwen subgoals for the OpenFly vln_history manifest."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from llava.navigation.schemas import (
    Decomposition,
    DecompositionValidationError,
    Subgoal,
    instruction_sha256,
    load_decomposition,
)

PROMPT_VERSION = "openfly-v2"
SYSTEM_PROMPT = """Split the OpenFly instruction into the fewest ordered, executable navigation
phases that preserve all explicit requirements. Each phase needs an observable
completion condition. Split at a separate maneuver or waypoint with a distinct
completion condition. Keep an approach and arrival at the same target together.

Keep the color, shape, size, material, window pattern, and floor count of the
same target together in its landmark description. Do not make standalone
identify, verify, inspect, or assess phases for appearance. Preserve direction,
order, altitude, relative position, and explicit stop requirements. Attach a
stop at the destination to the final completion condition. Do not add actions,
distances, landmarks, or checkpoints. Make each termination an observable
event or state, such as reaching the tower or passing its left side.

Examples:
"Fly directly to the small white-and-blue octagonal two-story building."
Use one phase: fly directly to that building and finish upon reaching it.
"Fly to the red tower, turn left there, then fly past the bridge."
Use three phases: reach the red tower, finish the left turn, pass the bridge.

Return only a JSON object with a "subgoals" array containing 1 to 32 items.
Each item must have exactly id, action, landmark, landmark_type, termination,
and max_steps. Use consecutive integer IDs starting at 1. Use a concrete noun
phrase for landmark and exactly "scene" or "object" for landmark_type. For
movement without a named landmark, use "route ahead" with type "scene".
Use a positive integer for max_steps as an estimated execution timeout.
"""
PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Episode:
    episode_id: str
    instruction: str
    num_steps: int


def read_manifest(path, dataset_info):
    episodes = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode_id = str(row["episode_id"])
            if not episode_id.isascii() or not episode_id.isdecimal() or episode_id in seen:
                raise ValueError(f"Invalid or duplicate episode ID at {path}:{line_number}")
            if type(row["num_steps"]) is not int or row["num_steps"] < 1:
                raise ValueError(f"Invalid step count for episode {episode_id}")
            instruction_sha256(row["instruction"])
            seen.add(episode_id)
            episodes.append(Episode(episode_id, row["instruction"], row["num_steps"]))
    metadata = json.loads(dataset_info.read_text(encoding="utf-8"))
    train = next(split for split in metadata["splits"] if split["name"] == "train")
    expected = sum(map(int, train["shardLengths"]))
    if not episodes or len(episodes) != expected:
        raise ValueError(f"Expected {expected} train episodes in {path}; found {len(episodes)}")
    return episodes


def validate_stages(subgoals):
    seen = set()
    for index, subgoal in enumerate(subgoals, 1):
        if subgoal.id != f"g{index}":
            raise ValueError("Subgoal IDs must be consecutive, starting at 1")
        action = subgoal.action.strip().casefold().rstrip(".")
        if action in {"verify", "identify", "inspect", "assess", "confirm"}:
            raise ValueError(
                f"Subgoal {index} checks appearance only. Fold its landmark details into the navigation phase."
            )
        termination = subgoal.termination.strip().casefold().rstrip(".")
        if termination in {"done", "complete", "completed", "completing", "reaching", "finished"}:
            raise ValueError(f"Subgoal {index} needs a concrete, observable termination condition")
        key = (action, subgoal.landmark.strip().casefold(), termination)
        if key in seen:
            raise ValueError(f"Subgoal {index} duplicates an earlier navigation phase")
        seen.add(key)


def parse_response(response, episode, backend):
    payload = json.loads(response)
    if not isinstance(payload, dict) or set(payload) != {"subgoals"} or not isinstance(payload["subgoals"], list):
        raise ValueError("Return one JSON object containing only a subgoals array")
    for index, row in enumerate(payload["subgoals"], 1):
        if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] != index:
            raise ValueError("Use consecutive integer IDs starting at 1")
        if row.get("landmark_type") not in ("scene", "object"):
            raise ValueError(f"Subgoal {index} must use 'scene' or 'object' as landmark_type")
    subgoals = tuple(Subgoal.from_dict(row) for row in payload["subgoals"])
    validate_stages(subgoals)
    return Decomposition(
        episode.episode_id, episode.instruction, instruction_sha256(episode.instruction), backend, subgoals
    )


def cached_result(path, episode, backend):
    result = load_decomposition(path, expected_instruction=episode.instruction)
    same_backend = all(result.backend.get(key) == value for key, value in backend.items())
    if result.episode_id != episode.episode_id or not same_backend:
        raise ValueError("Episode ID or Qwen prompt/model settings differ")
    validate_stages(result.subgoals)
    return result


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_qwen(args):
    import torch
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) < Version("4.51.0"):
        raise RuntimeError("Qwen3 needs transformers>=4.51.0. Use the qwen3-decompose environment.")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, torch_dtype="auto", device_map={"": args.device}
    ).eval()

    @torch.inference_mode()
    def generate(messages):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for message in messages
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        output = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return generate


def finish_episode(episode, response, backend, generate, max_attempts):
    best = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = parse_response(response, episode, {**backend, "attempt": attempt})
        except (ValueError, TypeError) as error:
            feedback = str(error)
        else:
            if len(result.subgoals) <= episode.num_steps:
                return result
            if best is None or len(result.subgoals) < len(best.subgoals):
                best = result
            feedback = (
                f"The output has {len(result.subgoals)} phases for {episode.num_steps} recorded steps. "
                "Merge redundant phases where possible. Preserve every explicit maneuver and waypoint."
            )
        if attempt < max_attempts:
            message = f"{episode.instruction}\n\nRevise the decomposition. {feedback} Return the full JSON object."
            (response,) = generate([message])
    if best is not None:
        return best
    raise DecompositionValidationError(feedback)


def verify_all(output_root, episodes, backend):
    invalid, ot_ineligible = [], []
    for episode in episodes:
        try:
            result = cached_result(output_root / f"{episode.episode_id}.json", episode, backend)
        except (OSError, ValueError, TypeError) as error:
            invalid.append({"episode_id": episode.episode_id, "error": str(error)})
            continue
        if len(result.subgoals) > episode.num_steps:
            ot_ineligible.append(
                {"episode_id": episode.episode_id, "steps": episode.num_steps, "subgoals": len(result.subgoals)}
            )
    report = {
        **backend,
        "expected": len(episodes),
        "valid": len(episodes) - len(invalid),
        "ot_eligible": len(episodes) - len(invalid) - len(ot_ineligible),
        "invalid": invalid,
        "ot_ineligible": ot_ineligible,
    }
    write_json(output_root / "coverage.json", report)
    print(f"Valid decompositions {report['valid']}/{len(episodes)}. OT ineligible {len(ot_ineligible)}.", flush=True)
    return int(bool(invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-info", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.max_attempts, args.num_workers) < 1:
        parser.error("Batch size, token and retry limits, and worker count must be positive")
    if not 0 <= args.worker_index < args.num_workers:
        parser.error("Worker index must be between zero and worker count minus one")

    episodes = read_manifest(args.manifest, args.dataset_info)
    args.output_root.mkdir(parents=True, exist_ok=True)
    backend = {
        "kind": "local_qwen",
        "model": str(args.model_path.resolve()),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": PROMPT_SHA256,
    }
    if args.check_only:
        return verify_all(args.output_root, episodes, backend)
    assigned = episodes[args.worker_index::args.num_workers]
    pending = []
    for episode in assigned:
        try:
            cached_result(args.output_root / f"{episode.episode_id}.json", episode, backend)
        except (OSError, TypeError, ValueError):
            pending.append(episode)
    print(f"Assigned={len(assigned)} cached={len(assigned) - len(pending)} pending={len(pending)}", flush=True)
    if not pending:
        return 0

    generate = load_qwen(args)
    generation_backend = {**backend, "max_new_tokens": args.max_new_tokens, "max_attempts": args.max_attempts}
    failed = 0
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        responses = generate([episode.instruction for episode in batch])
        for index, (episode, response) in enumerate(zip(batch, responses, strict=True), start + 1):
            try:
                result = finish_episode(episode, response, generation_backend, generate, args.max_attempts)
            except DecompositionValidationError as error:
                failed += 1
                print(f"[{index}/{len(pending)}] failed episode={episode.episode_id}: {error}", flush=True)
                continue
            write_json(args.output_root / f"{episode.episode_id}.json", asdict(result))
            print(f"[{index}/{len(pending)}] episode={episode.episode_id} subgoals={len(result.subgoals)}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
