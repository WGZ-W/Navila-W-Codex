import json
import shutil
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset
from transformers import PretrainedConfig, Trainer, TrainerCallback

from llava.train.args import TrainingArguments
from llava.train.checkpoint import validate_split_checkpoint
from llava.train.llava_trainer import LLaVATrainer


COMPONENT_FILES = {
    "llm": "pytorch_model.bin",
    "vision_tower": "pytorch_model.bin",
    "mm_projector": "pytorch_model.bin",
    "action_head": "pytorch_model.bin",
    "history_mamba": "history_mamba.pth",
    "history_projector": "pytorch_model.bin",
}


class SplitModel(nn.Module):
    """Small CPU analogue of NaVILA's component save/load contract."""

    def __init__(self):
        super().__init__()
        for name in COMPONENT_FILES:
            setattr(self, name, nn.Linear(2, 2))
        self.llm.requires_grad_(False)
        self.vision_tower.requires_grad_(False)
        self.config = PretrainedConfig(
            llm_cfg={}, vision_tower_cfg={}, mm_projector_cfg={},
            enable_action_head=True, enable_history_mamba=True,
        )

    def forward(self, features, action_labels):
        current = self.mm_projector(self.vision_tower(features))
        history = self.history_projector(self.history_mamba(features))
        logits = self.action_head(self.llm(current + history))
        return {"loss": F.cross_entropy(logits.float(), action_labels), "logits": logits}

    def save_pretrained(self, directory, state_dict=None):
        root = Path(directory)
        self.config.save_pretrained(root)
        state_dict = self.state_dict() if state_dict is None else state_dict
        for name, filename in COMPONENT_FILES.items():
            component_dir = root / name
            component_dir.mkdir(parents=True, exist_ok=True)
            (component_dir / "config.json").write_text("{}")
            prefix = name + "."
            tensors = {key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)}
            torch.save(tensors, component_dir / filename)

    @classmethod
    def load_components(cls, directory):
        root = Path(directory).resolve()
        model = cls()
        for name, filename in COMPONENT_FILES.items():
            getattr(model, name).load_state_dict(torch.load(root / name / filename, map_location="cpu", weights_only=True))
        model.config = PretrainedConfig.from_json_file(root / "config.json")
        model.config.resume_path = str(root)
        model._preloaded_checkpoint_path = str(root)
        return model


class Stream(IterableDataset):
    def __len__(self):
        return 16

    def __iter__(self):
        for index in range(16):
            yield {"features": torch.tensor([index / 16, 0.5]), "action_labels": torch.tensor(index % 2)}


def args_for(directory, **kwargs):
    options = dict(
        output_dir=str(directory), use_cpu=True, report_to="none", disable_tqdm=True,
        dispatch_batches=False, per_device_train_batch_size=2,
        max_steps=2, logging_steps=1, save_strategy="steps", save_steps=2,
    )
    options.update(kwargs)
    return TrainingArguments(**options)


@pytest.fixture
def checkpoint(tmp_path):
    trainer = LLaVATrainer(model=SplitModel(), args=args_for(tmp_path), train_dataset=Stream())
    trainer.train()
    return tmp_path / "checkpoint-2"


@pytest.mark.parametrize("batch_size, accumulation", [(2, 1), (1, 2)])
def test_split_resume_restores_optimizer_scheduler_step_and_rng(tmp_path, monkeypatch, batch_size, accumulation):
    class StopAtTwo(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                control.should_training_stop = True
            return control

    first = LLaVATrainer(
        model=SplitModel(), args=args_for(tmp_path, max_steps=3), train_dataset=Stream(), callbacks=[StopAtTwo()]
    )
    first.train()
    checkpoint = tmp_path / "checkpoint-2"
    saved_optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    saved_scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    model = SplitModel.load_components(checkpoint)
    starting_weights = {key: value.clone() for key, value in model.state_dict().items()}

    class ObserveResume(TrainerCallback):
        started = False
        steps = []

        def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
            assert state.global_step == 2
            assert optimizer.param_groups[0]["lr"] == saved_optimizer["param_groups"][0]["lr"]
            assert lr_scheduler.last_epoch == saved_scheduler["last_epoch"] == 2
            assert all(int(values["step"]) == 2 for values in optimizer.state.values())
            assert all(torch.equal(value, starting_weights[key]) for key, value in model.state_dict().items())
            self.started = True

        def on_step_end(self, args, state, control, **kwargs):
            self.steps.append(state.global_step)

    observer = ObserveResume()
    resumed = LLaVATrainer(
        model=model, args=args_for(tmp_path, max_steps=3, per_device_train_batch_size=batch_size,
                                  gradient_accumulation_steps=accumulation),
        train_dataset=Stream(), callbacks=[observer]
    )
    restored_rng_paths = []
    restore_rng = resumed._load_rng_state

    def record_rng(path):
        restored_rng_paths.append(Path(path).resolve())
        return restore_rng(path)

    monkeypatch.setattr(resumed, "_load_rng_state", record_rng)
    result = resumed.train(resume_from_checkpoint=True)
    assert result.global_step == 3
    assert observer.started and observer.steps == [3]
    assert restored_rng_paths == [checkpoint.resolve()]
    assert all(int(values["step"]) == 3 for values in resumed.optimizer.state.values())
    assert not hasattr(model, "_preloaded_checkpoint_path")
    assert resumed._train_batch_size == batch_size
    assert resumed.state.train_batch_size == batch_size


@pytest.mark.parametrize("missing", ["action_head/pytorch_model.bin", "optimizer.pt", "rng_state.pth"])
def test_incomplete_split_checkpoint_is_not_silently_accepted(checkpoint, missing):
    model = SplitModel.load_components(checkpoint)
    trainer = LLaVATrainer(model=model, args=args_for(checkpoint.parent))
    (checkpoint / missing).unlink()
    with pytest.raises(ValueError, match="Incomplete split checkpoint"):
        trainer._load_from_checkpoint(str(checkpoint))


def test_matching_config_path_without_constructor_provenance_is_rejected(checkpoint):
    model = SplitModel()
    model.config.resume_path = str(checkpoint)
    trainer = LLaVATrainer(model=model, args=args_for(checkpoint.parent))
    with pytest.raises(ValueError, match="must be loaded by the model constructor"):
        trainer._load_from_checkpoint(str(checkpoint))


def test_preloading_a_different_checkpoint_is_rejected(checkpoint):
    other = checkpoint.parent / "checkpoint-1"
    shutil.copytree(checkpoint, other)
    model = SplitModel.load_components(other)
    trainer = LLaVATrainer(model=model, args=args_for(checkpoint.parent))
    with pytest.raises(ValueError, match="must be loaded by the model constructor"):
        trainer._load_from_checkpoint(str(checkpoint))


def test_missing_hf_shard_and_ddp_rng_are_rejected(checkpoint):
    directory = checkpoint / "llm"
    (directory / "pytorch_model.bin").unlink()
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "missing.safetensors"}}))
    with pytest.raises(ValueError, match="missing.safetensors"):
        validate_split_checkpoint(str(checkpoint))
    (directory / "missing.safetensors").write_bytes(b"fixture")
    for rank in range(3):
        (checkpoint / f"rng_state_{rank}.pth").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="rng_state_3.pth"):
        validate_split_checkpoint(str(checkpoint), world_size=4)


def test_unified_hf_checkpoints_keep_the_default_loader(tmp_path, monkeypatch):
    (tmp_path / "llm").mkdir()
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    calls = []
    monkeypatch.setattr(Trainer, "_load_from_checkpoint", lambda self, path, model=None: calls.append(path))
    trainer = LLaVATrainer(model=SplitModel(), args=args_for(tmp_path))
    trainer._load_from_checkpoint(str(tmp_path))
    assert calls == [str(tmp_path)]
