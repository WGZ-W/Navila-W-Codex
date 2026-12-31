#!/usr/bin/env python3
"""Generate validated AirVLN subgoals using a local Qwen model, before navigation."""

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SYSTEM_PROMPT = (
    "Decompose a navigation instruction into ordered subgoals. Return only one JSON object with a "
    "'subgoals' array. Every subgoal must contain exactly id, action, landmark, landmark_type, termination, "
    "and max_steps. id must be a positive integer starting at 1. landmark_type must be exactly the lowercase "
    "English value 'scene' or 'object' (never Chinese or another synonym). "
    "Return between one and thirty-two subgoals. "
    "landmark must always be a non-empty concrete noun phrase. For movement without a named landmark, use "
    "'route ahead' as the landmark and landmark_type 'scene'. "
    "Do not include reasoning, Markdown, code fences, or any text outside the JSON object."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/mnt/sdd/weiguanzhao/AirVLN_ws"))
    parser.add_argument("--dataset", choices=["aerialvln", "aerialvln-s"], default="aerialvln")
    parser.add_argument("--split", choices=["train", "val_seen", "val_unseen", "test"], default="val_unseen")
    parser.add_argument("--episodes", type=int, default=-1)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model-path", type=Path, default=Path("/mnt/sdc/weiguanzhao/Qwen3-8B"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.max_attempts <= 0:
        parser.error("Generation limits must be positive")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llava.navigation.airvln import episode_decomposition, read_episodes
    from llava.navigation.schemas import Decomposition, Subgoal, instruction_sha256

    if args.output_root is not None:
        output = args.output_root
    elif args.dataset == "aerialvln":
        output = ROOT / "data/airvln/decompositions" / args.split
    else:
        output = ROOT / "data/airvln/decompositions/aerialvln-s" / args.split
    output.mkdir(parents=True, exist_ok=True)
    episodes = read_episodes(args.workspace, args.split, args.episodes, dataset=args.dataset)
    pending = []
    for episode in episodes:
        try:
            episode_decomposition(output, episode)
        except (OSError, ValueError, TypeError):
            pending.append(episode)
    print(f"Cached={len(episodes) - len(pending)}; pending={len(pending)}; output={output}", flush=True)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", local_files_only=True)
        .to(args.device)
        .eval()
    )
    model.requires_grad_(False)
    for index, episode in enumerate(pending, start=1):
        instruction = episode["instruction"]["instruction_text"]
        error = None
        for attempt in range(args.max_attempts):
            message = (
                instruction
                if error is None
                else f"{instruction}\nReturn a replacement JSON object. Previous error: {error}"
            )
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                tokens = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            response = tokenizer.decode(tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            try:
                match = re.search(r"\{.*\}", response, re.DOTALL)
                if match is None:
                    raise ValueError("Response contains no JSON object")
                payload = json.loads(match.group(0))
                result = Decomposition(
                    episode_id=str(episode["episode_id"]),
                    instruction=instruction,
                    instruction_sha256=instruction_sha256(instruction),
                    backend={
                        "kind": "local_qwen",
                        "model": str(args.model_path),
                        "prompt_version": "v1",
                        "attempt": attempt + 1,
                        "do_sample": False,
                    },
                    subgoals=tuple(Subgoal.from_dict(item) for item in payload["subgoals"]),
                )
                break
            except (ValueError, KeyError, TypeError) as caught:
                error = str(caught)
        else:
            raise RuntimeError(f"Invalid decomposition for {episode['episode_id']}: {error}")
        target = output / f"{episode['episode_id']}.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema_version": result.schema_version,
                    "episode_id": result.episode_id,
                    "instruction": result.instruction,
                    "instruction_sha256": result.instruction_sha256,
                    "backend": dict(result.backend),
                    "subgoals": [item.to_dict() for item in result.subgoals],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        temporary.replace(target)
        print(f"[{index}/{len(pending)}] {result.episode_id}: {len(result.subgoals)} subgoals", flush=True)


if __name__ == "__main__":
    main()
