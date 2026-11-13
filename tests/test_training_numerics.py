import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset

from llava.train import numerics
from llava.train.args import DataArguments, ModelArguments, TrainingArguments
from llava.train.llava_trainer import LLaVATrainer
from llava.train.numerics import FiniteParametersCallback, promote_trainable_parameters
from llava.train.utils import prepare_config_for_training


class TinySSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.A_log = nn.Parameter(torch.ones(2))
        self.D = nn.Parameter(torch.ones(2))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        self.proj = nn.Linear(2, 2)

    def forward(self, x):
        return self.proj(x) * self.D + self.A_log


class BadBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.sum()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(ctx.saved_tensors[0], float("nan"))


class TinyClassifier(nn.Module):
    def __init__(self, bad_backward=False):
        super().__init__()
        self.frozen = nn.Linear(2, 2, dtype=torch.bfloat16).requires_grad_(False)
        self.mm_projector = nn.Linear(2, 2)
        self.history_mamba = TinySSM()
        self.action_head = nn.Linear(2, 2)
        self.bad_backward = bad_backward

    def forward(self, features, action_labels):
        hidden = self.history_mamba(self.mm_projector(features))
        logits = self.action_head(hidden)
        loss = BadBackward.apply(logits) if self.bad_backward else F.cross_entropy(logits.float(), action_labels)
        return {"loss": loss, "logits": logits}


class TinyStream(IterableDataset):
    def __len__(self):
        return 8

    def __iter__(self):
        for index in range(8):
            yield {"features": torch.tensor([0.25, 0.5]), "action_labels": torch.tensor(index % 2)}


def training_args(tmp_path, **kwargs):
    options = dict(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        disable_tqdm=True,
        save_strategy="no",
        dispatch_batches=False,
    )
    options.update(kwargs)
    return TrainingArguments(**options)


def test_fp32_promotion_preserves_frozen_parameters_and_mamba_flags():
    model = TinyClassifier().to(torch.bfloat16)
    parameter = model.history_mamba.A_log
    parameter.grad = torch.ones_like(parameter)
    promote_trainable_parameters(model)
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    assert model.frozen.weight.dtype == torch.bfloat16
    assert model.history_mamba.A_log is parameter
    assert parameter._no_weight_decay
    assert parameter.grad.dtype == torch.float32


@pytest.mark.parametrize("projector_lr", [None, 3e-5])
def test_optimizer_respects_mamba_no_weight_decay(tmp_path, projector_lr):
    model = TinyClassifier()
    trainer = LLaVATrainer(model=model, args=training_args(tmp_path, mm_projector_lr=projector_lr, weight_decay=0.01))
    optimizer = trainer.create_optimizer()
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    assert groups[id(model.history_mamba.A_log)]["weight_decay"] == 0
    assert groups[id(model.history_mamba.D)]["weight_decay"] == 0
    assert groups[id(model.history_mamba.proj.weight)]["weight_decay"] == 0.01
    if projector_lr is not None:
        assert groups[id(model.mm_projector.weight)]["lr"] == projector_lr


def test_nonfinite_forward_reports_the_branch_before_backward(tmp_path):
    model = TinyClassifier()
    trainer = LLaVATrainer(model=model, args=training_args(tmp_path))
    with torch.no_grad():
        model.history_mamba.D.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="forward.*history_mamba"):
        trainer.training_step(model, {"features": torch.ones(1, 2), "action_labels": torch.tensor([0])})
    assert all(p.grad is None for p in model.parameters())


def test_finite_loss_with_nan_gradient_aborts_before_update(tmp_path):
    model = TinyClassifier(bad_backward=True)
    before = model.action_head.weight.detach().clone()
    trainer = LLaVATrainer(model=model, args=training_args(tmp_path))
    with pytest.raises(FloatingPointError, match="backward.*gradient:"):
        trainer.training_step(model, {"features": torch.ones(1, 2), "action_labels": torch.tensor([0])})
    assert torch.equal(model.action_head.weight, before)


@pytest.mark.parametrize("checks", [{"loss": torch.tensor(True)}, {}])
def test_other_ddp_rank_failure_is_propagated(monkeypatch, checks):
    monkeypatch.setattr(numerics.dist, "is_available", lambda: True)
    monkeypatch.setattr(numerics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(numerics.dist, "all_reduce", lambda flag, op: flag.fill_(1))
    with pytest.raises(FloatingPointError, match="another distributed rank"):
        numerics.require_finite(checks, torch.device("cpu"), "forward")


def test_parameter_and_restored_optimizer_corruption_are_rejected(tmp_path):
    model = TinyClassifier()
    optimizer = torch.optim.AdamW(model.parameters())
    callback = FiniteParametersCallback()
    args, state = training_args(tmp_path), SimpleNamespace(global_step=1)
    optimizer.state[model.action_head.weight]["exp_avg"] = torch.full_like(model.action_head.weight, float("nan"))
    with pytest.raises(FloatingPointError, match="optimizer initialization"):
        callback.on_train_begin(args, state, None, model=model, optimizer=optimizer)
    with torch.no_grad():
        model.action_head.weight.fill_(float("inf"))
    with pytest.raises(FloatingPointError, match="parameter update.*action_head.weight"):
        callback.on_step_end(args, state, None, model=model)


@pytest.mark.parametrize("mode", ["strict", "step"])
def test_corrupt_optimizer_update_stops_before_checkpoint_save(tmp_path, mode):
    model = TinyClassifier()

    class CorruptingSGD(torch.optim.SGD):
        def step(self, closure=None):
            result = super().step(closure)
            with torch.no_grad():
                model.action_head.weight.fill_(float("nan"))
            return result

    optimizer = CorruptingSGD(model.parameters(), lr=0.01)
    trainer = LLaVATrainer(
        model=model,
        args=training_args(tmp_path, max_steps=1, save_strategy="steps", save_steps=1, nonfinite_check_mode=mode),
        train_dataset=TinyStream(),
        optimizers=(optimizer, None),
    )
    with pytest.raises(FloatingPointError, match="parameter update.*action_head.weight"):
        trainer.train()
    assert not list(tmp_path.glob("*checkpoint*"))


@pytest.mark.parametrize("batch_size", [2, 8])
@pytest.mark.parametrize("mode", ["strict", "step"])
def test_bf16_amp_training_keeps_fp32_optimizer_states(tmp_path, batch_size, mode):
    model = TinyClassifier()
    trainer = LLaVATrainer(
        model=model,
        args=training_args(
            tmp_path,
            bf16=True,
            max_steps=2,
            logging_steps=1,
            gradient_accumulation_steps=2,
            per_device_train_batch_size=batch_size,
            nonfinite_check_mode=mode,
        ),
        train_dataset=TinyStream(),
    )
    output = trainer.train()
    assert output.training_loss > 0
    assert trainer.state.global_step == 2
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert all(entry["grad_norm"] > 0 for entry in logs)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    for values in trainer.optimizer.state.values():
        assert values["exp_avg"].dtype == torch.float32
        assert values["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("max_grad_norm", [0, 0.5])
def test_step_checks_abort_bad_gradients_before_optimizer_update(tmp_path, max_grad_norm):
    model = TinyClassifier(bad_backward=True)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    trainer = LLaVATrainer(
        model=model,
        args=training_args(
            tmp_path,
            nonfinite_check_mode="step",
            max_steps=1,
            max_grad_norm=max_grad_norm,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
        ),
        train_dataset=TinyStream(),
    )
    # An epoch is shorter than accumulation: Trainer forces synchronization only
    # after training_step returns. Both clipping and the optimizer hook must work.
    with pytest.raises(FloatingPointError, match="gradient"):
        trainer.train()
    assert trainer.state.global_step == 0
    assert not trainer.optimizer.state
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


def test_step_checks_retain_bad_first_microbatch_even_with_finite_gradients(tmp_path):
    class BadFirstLogits(TinyClassifier):
        calls = 0

        def forward(self, features, action_labels):
            outputs = super().forward(features, action_labels)
            self.calls += 1
            if self.calls == 1:
                # Loss and backward remain finite; only the diagnostic logits fail.
                outputs["logits"] = torch.full_like(outputs["logits"], float("nan"))
            return outputs

    model = BadFirstLogits()
    before = model.action_head.weight.detach().clone()
    trainer = LLaVATrainer(
        model=model,
        args=training_args(
            tmp_path,
            nonfinite_check_mode="step",
            max_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
        ),
        train_dataset=TinyStream(),
    )
    with pytest.raises(FloatingPointError, match="accumulation.*logits"):
        trainer.train()
    assert model.calls == 4
    assert torch.equal(model.action_head.weight, before)


@pytest.mark.parametrize("max_grad_norm", [0, 0.5])
def test_step_checks_preserve_finite_optimizer_updates(tmp_path, max_grad_norm):
    states = []
    for mode in ("strict", "step"):
        torch.manual_seed(17)
        model = TinyClassifier()
        trainer = LLaVATrainer(
            model=model,
            args=training_args(
                tmp_path / mode,
                nonfinite_check_mode=mode,
                max_steps=3,
                max_grad_norm=max_grad_norm,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
            ),
            train_dataset=TinyStream(),
        )
        trainer.train()
        states.append(model.state_dict())
        assert not trainer._pending_numerical_checks
    for name in states[0]:
        torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)


def test_step_checks_reuse_clipping_norm_and_coordinate_twice_per_update(tmp_path, monkeypatch):
    from llava.train import llava_trainer

    contexts = []
    original_check = numerics.require_finite

    def record(checks, device, context):
        contexts.append(context)
        return original_check(checks, device, context)

    def unexpected_gradient_scan(*args, **kwargs):
        pytest.fail("Step checks should reuse Accelerate's clipping norm")

    monkeypatch.setattr(numerics, "require_finite", record)
    monkeypatch.setattr(llava_trainer, "require_finite", record)
    monkeypatch.setattr(llava_trainer, "check_gradient_norm", unexpected_gradient_scan)
    trainer = LLaVATrainer(
        model=TinyClassifier(),
        args=training_args(
            tmp_path,
            nonfinite_check_mode="step",
            max_steps=2,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
        ),
        train_dataset=TinyStream(),
    )
    trainer.train()
    assert sum(context.startswith("accumulation before optimizer") for context in contexts) == 2
    assert sum(context.startswith("parameter update") for context in contexts) == 3  # Includes initialization.
    assert len(contexts) == 6  # Two initialization checks, then two per update.


def test_step_mode_evaluation_checks_are_immediate(tmp_path):
    model = TinyClassifier()
    trainer = LLaVATrainer(model=model, args=training_args(tmp_path, nonfinite_check_mode="step"))
    with torch.no_grad():
        model.history_mamba.D.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="forward.*history_mamba"):
        trainer.compute_loss(model, {"features": torch.ones(1, 2), "action_labels": torch.tensor([0])})
    assert not trainer._pending_numerical_checks


@pytest.mark.parametrize("bf16, fp16, expected", [(True, False, "torch.bfloat16"), (False, False, "torch.float32")])
def test_config_dtype_follows_mixed_precision_flags(tmp_path, bf16, fp16, expected):
    config = SimpleNamespace()
    prepare_config_for_training(
        config, ModelArguments(), training_args(tmp_path, bf16=bf16, fp16=fp16), DataArguments()
    )
    assert config.model_dtype == expected
    assert config.trainable_params_fp32


def test_mamba_fp32_master_weights_load_legacy_checkpoint(tmp_path):
    pytest.importorskip("mamba_ssm")
    from llava.model.history_mamba import build_history_mamba

    config = SimpleNamespace(
        model_dtype="torch.bfloat16",
        tune_history_mamba=True,
        trainable_params_fp32=False,
        history_num_frames=2,
        history_image_size=32,
        history_patch_size=16,
        history_hidden_size=8,
        history_depth=1,
    )
    legacy = build_history_mamba(config)
    checkpoint = tmp_path / "history.pth"
    torch.save(legacy.state_dict(), checkpoint)
    config.trainable_params_fp32 = True
    restored = build_history_mamba(config, str(checkpoint))
    assert all(p.dtype == torch.float32 for p in restored.parameters())
    assert restored.blocks[0].mamba.A_log._no_weight_decay
    for name, value in restored.state_dict().items():
        assert torch.equal(value, legacy.state_dict()[name].float())


def test_projector_reload_does_not_round_fp32_master_weights(tmp_path):
    from llava.model.multimodal_projector.builder import build_mm_projector

    config = SimpleNamespace(
        model_dtype="torch.bfloat16",
        trainable_params_fp32=True,
        tune_mm_projector=True,
        resume_path=None,
        mm_hidden_size=4,
        hidden_size=8,
    )
    model = build_mm_projector("linear", config)
    with torch.no_grad():
        model.layers.weight.fill_(1.00001)
    model.save_pretrained(tmp_path / "projector")
    config.resume_path = str(tmp_path)
    restored = build_mm_projector(str(tmp_path / "projector"), config)
    assert restored.layers.weight.dtype == torch.float32
    assert torch.equal(model.layers.weight, restored.layers.weight)


def test_action_head_starts_with_fp32_master_parameters():
    from llava.model.language_model.llava_llama import LlavaLlamaModel

    llm = nn.Linear(8, 8, dtype=torch.bfloat16)
    llm.config = SimpleNamespace(hidden_size=8)
    model = SimpleNamespace(
        action_head=None,
        get_llm=lambda: llm,
        config=SimpleNamespace(trainable_params_fp32=True, tune_action_head=True),
    )
    head = LlavaLlamaModel.initialize_action_head(model)
    assert all(p.dtype == torch.float32 for p in head.parameters())
    assert llm.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("episode_buffer", [None, "16"])
@pytest.mark.parametrize("train_mode", ["frozen", "lora"])
def test_launcher_passes_stability_parameters_and_blocks_implicit_resume(tmp_path, episode_buffer, train_mode):
    executable = tmp_path / "bin" / "torchrun"
    executable.parent.mkdir()
    executable.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@"\n'
        'printf "exported episode buffer: %s\\n" "$OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER"\n'
        'printf "exported bounded pipeline: %s/%s/%s\\n" "$OPENFLY_RLDS_READ_CYCLE_LENGTH" "$OPENFLY_RLDS_PARALLEL_CALLS" "$OPENFLY_RLDS_PREFETCH"\n'
        'printf "exported memory directory: %s\\n" "$OPENFLY_MEMORY_LOG_DIR"\n'
    )
    executable.chmod(0o755)
    data_root = tmp_path / "data"
    (data_root / "vln_history").mkdir(parents=True)
    output = tmp_path / "output"
    env = dict(
        os.environ,
        PATH=f"{executable.parent}:{os.environ['PATH']}",
        OPENFLY_RLDS_ROOT=str(data_root),
        OUTPUT_DIR=str(output),
        LEARNING_RATE="2e-5",
        MAX_STEPS="500",
        IGKS_MODE="disabled",
        ALLOW_AUTO_RESUME="0",
        TRAIN_MODE=train_mode,
        LORA_R="8",
        LORA_ALPHA="16",
        LORA_DROPOUT="0.1",
        LORA_TARGET_MODULES="q_proj,v_proj",
        TRAIN_RUN_ID="unit-test",
        TRAIN_LOG_DIR=str(output / "logs"),
        TRAIN_LOG_FILE=str(output / "logs" / "train-test.log"),
        OPENFLY_RLDS_READ_CYCLE_LENGTH="2",
        OPENFLY_RLDS_PARALLEL_CALLS="1",
        OPENFLY_RLDS_PREFETCH="0",
    )
    env.pop("OPENFLY_MEMORY_LOG_DIR", None)
    env.pop("OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER", None)
    if episode_buffer is not None:
        env["OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER"] = episode_buffer
    launcher = Path(__file__).resolve().parents[1] / "scripts/train/openfly_action_head.sh"
    result = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    expected_buffer = episode_buffer or "32"
    assert f"RLDS episode shuffle buffer per process: {expected_buffer}" in result.stdout
    assert f"exported episode buffer: {expected_buffer}" in result.stdout
    assert "exported bounded pipeline: 2/1/0" in result.stdout
    assert f"exported memory directory: {output / 'logs' / 'memory-unit-test'}" in result.stdout
    enabled = "True" if train_mode == "lora" else "False"
    for setting in (
        f"--lora_enable\n{enabled}",
        f"--lora_llm\n{enabled}",
        "--lora_vt\nFalse",
        "--tune_language_model\nFalse",
        "--lora_r\n8",
        "--lora_alpha\n16",
        "--lora_dropout\n0.1",
        "--lora_target_modules\nq_proj,v_proj",
    ):
        assert setting in result.stdout
    for setting in (
        "--learning_rate\n2e-5",
        "--max_steps\n500",
        "--trainable_params_fp32\nTrue",
        "--fail_on_nonfinite\nTrue",
        "--logging_nan_inf_filter\nFalse",
    ):
        assert setting in result.stdout
    (output / "checkpoint-4000").mkdir()
    rejected = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "ALLOW_AUTO_RESUME=1" in rejected.stderr


@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5"])
def test_launcher_rejects_invalid_episode_buffer(value):
    env = dict(os.environ, OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER=value)
    launcher = Path(__file__).resolve().parents[1] / "scripts/train/openfly_action_head.sh"
    result = subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "OPENFLY_RLDS_EPISODE_SHUFFLE_BUFFER must be a positive integer" in result.stderr
