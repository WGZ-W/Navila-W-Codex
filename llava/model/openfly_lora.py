"""LLM-only LoRA and compact checkpoints for OpenFly action training."""

import json
import os
from pathlib import Path

import torch


MANIFEST = "openfly_lora.json"
BRANCHES = ("mm_projector", "history_mamba", "history_projector", "action_head")


def is_openfly_lora(path):
    return Path(path, MANIFEST).is_file()


def read_openfly_lora(path, world_size=None):
    """Validate lightweight artifacts before loading the base 8B model."""
    root = Path(path)
    required = [MANIFEST, "config.json", "adapter_config.json", "non_lora_trainables.bin"]
    if world_size is not None:
        required += ["trainer_state.json", "optimizer.pt", "scheduler.pt"]
        required += ["rng_state.pth"] if world_size == 1 else [f"rng_state_{rank}.pth" for rank in range(world_size)]
    for filename in required:
        target = root / filename
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError(f"Incomplete OpenFly LoRA checkpoint: missing or empty {target}")
    if not any(
        (root / name).is_file() and (root / name).stat().st_size
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise ValueError(f"Incomplete OpenFly LoRA checkpoint: missing adapter weights in {root}")
    with (root / MANIFEST).open() as handle:
        metadata = json.load(handle)
    if metadata.get("format_version") != 1 or not metadata.get("base_model"):
        raise ValueError(f"Invalid OpenFly LoRA manifest in {root}")
    if not isinstance(metadata.get("non_lora_keys"), list):
        raise ValueError(f"Missing non-LoRA parameter inventory in {root}")
    return metadata


def validate_openfly_lora_args(args):
    if not args.lora_llm or args.lora_vt or args.tune_language_model or args.tune_vision_tower:
        raise ValueError(
            "OpenFly LoRA requires lora_llm=True, lora_vt=False, "
            "tune_language_model=False and tune_vision_tower=False"
        )
    if args.bits != 16 or args.use_dora or args.lora_bias != "none":
        raise ValueError("OpenFly LoRA currently supports 16-bit base weights, standard LoRA and lora_bias=none")
    if args.deepspeed or args.fsdp or args.dpo:
        raise ValueError("OpenFly LoRA currently supports the DDP action trainer, not DeepSpeed/FSDP/DPO")
    if args.lora_r <= 0 or args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA rank/alpha must be positive and dropout must be in [0, 1)")


def configure_branches(model, args):
    for name in BRANCHES:
        module = getattr(model, name, None)
        if module is not None:
            module.requires_grad_(getattr(args, f"tune_{name}"))


def apply_openfly_lora(model, args, base_model):
    from peft import LoraConfig, get_peft_model

    validate_openfly_lora_args(args)
    targets = {name.strip() for name in args.lora_target_modules.split(",") if name.strip()}
    modules = [
        name
        for name, module in model.named_modules()
        if name.startswith("llm.")
        and name.rsplit(".", 1)[-1] in targets
        and isinstance(module, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] != "lm_head"
    ]
    matched = {name.rsplit(".", 1)[-1] for name in modules}
    if not targets or matched != targets:
        raise ValueError(f"LoRA target modules not found in the LLM: {sorted(targets - matched)}")
    # Generic PEFT forwards multimodal/action arguments unchanged. Its causal-LM
    # wrapper is unnecessary: this model returns action-classification outputs.
    wrapped = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=sorted(modules),
            bias="none",
            task_type=None,
        ),
    )
    base_model = str(Path(base_model).resolve()) if os.path.isdir(base_model) else str(base_model)
    wrapped.peft_config["default"].base_model_name_or_path = base_model
    model.config.openfly_lora_base_model = base_model
    model.config.openfly_training_mode = "lora"
    configure_branches(model, args)
    return wrapped


def load_openfly_lora(model, path, trainable=False, args=None):
    from peft import PeftConfig, PeftModel

    metadata = read_openfly_lora(path)
    if args is not None:
        validate_openfly_lora_args(args)
        saved = PeftConfig.from_pretrained(path)
        requested = {name.strip() for name in args.lora_target_modules.split(",") if name.strip()}
        saved_targets = {name.rsplit(".", 1)[-1] for name in saved.target_modules}
        if (
            saved.r != args.lora_r
            or saved.lora_alpha != args.lora_alpha
            or saved.lora_dropout != args.lora_dropout
            or saved_targets != requested
        ):
            raise ValueError("LoRA checkpoint settings differ from requested rank/alpha/dropout/target modules")
    state = torch.load(Path(path, "non_lora_trainables.bin"), map_location="cpu", weights_only=True)
    if set(state) != set(metadata["non_lora_keys"]):
        raise ValueError("OpenFly LoRA non-adapter weights do not match the saved inventory")
    parameters = dict(model.named_parameters())
    for name, tensor in state.items():
        if name.split(".", 1)[0] not in BRANCHES or name not in parameters:
            raise ValueError(f"Unexpected OpenFly LoRA trainable parameter: {name}")
        if parameters[name].shape != tensor.shape:
            raise ValueError(f"Shape mismatch for OpenFly LoRA parameter: {name}")
    model.load_state_dict(state, strict=False)
    wrapped = PeftModel.from_pretrained(model, path, is_trainable=trainable)
    model.config.openfly_lora_base_model = metadata["base_model"]
    model.config.openfly_training_mode = "lora"
    if trainable:
        configure_branches(model, args)
        expected = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad and "lora_" not in name
        }
        if expected != set(state):
            raise ValueError("Trainable branches differ from this LoRA checkpoint; use the saved branch settings")
        wrapped._preloaded_openfly_lora_path = str(Path(path).resolve())
    return wrapped


def save_openfly_lora(model, path, tokenizer=None):
    """Save only adapters and trainable navigation branches, never the frozen 8B."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    base = model.get_base_model()
    adapter_state = {
        name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if "lora_" in name
    }
    state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in base.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    }
    if not adapter_state or any(name.split(".", 1)[0] not in BRANCHES for name in state):
        raise ValueError("OpenFly LoRA must train LLM adapters and only the configured navigation branches")
    model.save_pretrained(root, state_dict=adapter_state, save_embedding_layers=False)
    base.config.architectures = [base.__class__.__name__]
    base.config.save_pretrained(root)
    torch.save(state, root / "non_lora_trainables.bin")
    if tokenizer is not None:
        tokenizer.save_pretrained(root)
    metadata = {"format_version": 1, "base_model": base.config.openfly_lora_base_model, "non_lora_keys": sorted(state)}
    with (root / MANIFEST).open("w") as handle:
        json.dump(metadata, handle, indent=2)
