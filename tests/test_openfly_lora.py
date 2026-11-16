import copy
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset
from transformers import LlamaConfig, LlamaForCausalLM, PretrainedConfig, PreTrainedModel, TrainerCallback

from llava.model.openfly_lora import (
    BRANCHES,
    apply_openfly_lora,
    load_openfly_lora,
    read_openfly_lora,
    save_openfly_lora,
)
from llava.train.args import TrainingArguments
from llava.train.llava_trainer import LLaVATrainer


class TinyActionModel(PreTrainedModel):
    config_class = PretrainedConfig

    def __init__(self, num_actions=10):
        super().__init__(PretrainedConfig(
            enable_action_head=True, enable_history_mamba=True, num_actions=num_actions,
            navigation_action_space="airvln" if num_actions == 8 else "openfly",
        ))
        self.llm = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        self.vision_tower = nn.Linear(4, 4)
        self.mm_projector = nn.Linear(4, 16)
        self.history_mamba = nn.Linear(4, 4)
        self.history_projector = nn.Linear(4, 16)
        self.action_head = nn.Linear(16, num_actions)

    def forward(self, features, action_labels=None):
        current = self.mm_projector(self.vision_tower(features))
        history = self.history_projector(self.history_mamba(features))
        hidden = self.llm.model(inputs_embeds=(current + history).unsqueeze(1), use_cache=False).last_hidden_state
        logits = self.action_head(hidden[:, -1])
        loss = F.cross_entropy(logits.float(), action_labels) if action_labels is not None else None
        return {"loss": loss, "logits": logits}


class Stream(IterableDataset):
    def __len__(self):
        return 16

    def __iter__(self):
        for index in range(16):
            yield {"features": torch.tensor([index / 16, 0.5, 0.2, -0.1]), "action_labels": torch.tensor(index % 10)}


def make_args(output, **kwargs):
    options = dict(
        output_dir=str(output),
        use_cpu=True,
        report_to="none",
        disable_tqdm=True,
        dispatch_batches=False,
        per_device_train_batch_size=2,
        max_steps=3,
        save_strategy="steps",
        save_steps=2,
        logging_steps=1,
        lora_enable=True,
        lora_llm=True,
        lora_r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_target_modules="q_proj,v_proj",
        tune_language_model=False,
        tune_vision_tower=False,
        tune_mm_projector=True,
        tune_history_mamba=True,
        tune_history_projector=True,
        tune_action_head=True,
    )
    options.update(kwargs)
    return TrainingArguments(**options)


def test_only_llm_adapters_and_navigation_branches_are_trainable(tmp_path):
    base = TinyActionModel()
    frozen_llm = copy.deepcopy(base.llm.state_dict())
    model = apply_openfly_lora(base, make_args(tmp_path), str(tmp_path / "base"))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert any("lora_" in name for name in trainable)
    assert all(".llm." in name for name in trainable if "lora_" in name)
    assert not any("vision_tower" in name or "lm_head" in name for name in trainable)
    for branch in BRANCHES:
        assert any(f".{branch}." in name for name in trainable)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    output = model(features=torch.randn(2, 4), action_labels=torch.tensor([0, 1]))
    output["loss"].backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for name, p in model.named_parameters() if "lora_B" in name
    )
    for branch in BRANCHES:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(base, branch).parameters())
    optimizer.step()
    for name, layer in base.llm.named_modules():
        if hasattr(layer, "base_layer"):
            assert torch.equal(layer.base_layer.weight, frozen_llm[name + ".weight"])


@pytest.mark.parametrize("num_actions", [8, 10])
def test_compact_save_reload_and_merge_preserve_predictions(tmp_path, num_actions):
    torch.manual_seed(4)
    base = TinyActionModel(num_actions)
    initial = copy.deepcopy(base.state_dict())
    model = apply_openfly_lora(base, make_args(tmp_path), str(tmp_path / "base"))
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data.add_(0.01)
    model.eval()
    features = torch.randn(2, 4)
    expected = model(features=features)["logits"].detach()
    save_openfly_lora(model, tmp_path)
    assert not (tmp_path / "llm").exists()
    assert not (tmp_path / "model.safetensors").exists()
    metadata = read_openfly_lora(tmp_path)
    assert all(name.split(".")[0] in BRANCHES for name in metadata["non_lora_keys"])
    restored_base = TinyActionModel(num_actions)
    restored_base.load_state_dict(initial)
    restored = load_openfly_lora(restored_base, tmp_path)
    restored.eval()
    torch.testing.assert_close(restored(features=features)["logits"], expected)
    merged = restored.merge_and_unload()
    merged.eval()
    torch.testing.assert_close(merged(features=features)["logits"], expected)


def test_trainer_resume_restores_adapters_branches_optimizer_and_step(tmp_path):
    class StopAtTwo(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                control.should_training_stop = True
            return control

    base = TinyActionModel()
    initial = copy.deepcopy(base.state_dict())
    args = make_args(tmp_path)
    model = apply_openfly_lora(base, args, str(tmp_path / "base"))
    trainer = LLaVATrainer(model=model, args=args, train_dataset=Stream(), callbacks=[StopAtTwo()])
    trainer.train()
    checkpoint = tmp_path / "checkpoint-2"
    read_openfly_lora(checkpoint, world_size=1)
    saved = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    restored_base = TinyActionModel()
    restored_base.load_state_dict(initial)
    model = load_openfly_lora(restored_base, checkpoint, trainable=True, args=args)

    class ObserveResume(TrainerCallback):
        checked = False

        def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
            assert state.global_step == lr_scheduler.last_epoch == 2
            assert all(int(value["step"]) == 2 for value in optimizer.state.values())
            assert all(torch.equal(parameter, saved[name]) for name, parameter in model.named_parameters())
            self.checked = True

    observer = ObserveResume()
    resumed = LLaVATrainer(model=model, args=args, train_dataset=Stream(), callbacks=[observer])
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert observer.checked
    assert resumed.state.global_step == 3
    assert all(int(value["step"]) == 3 for value in resumed.optimizer.state.values())


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"lora_llm": False}, "lora_llm=True"),
        ({"lora_vt": True}, "lora_vt=False"),
        ({"tune_language_model": True}, "tune_language_model=False"),
        ({"lora_target_modules": "nonexistent"}, "not found"),
        ({"lora_target_modules": "lm_head"}, "not found"),
    ],
)
def test_invalid_configuration_is_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        apply_openfly_lora(TinyActionModel(), make_args(tmp_path, **changes), str(tmp_path / "base"))


def test_checkpoint_rejects_missing_branch_weights_and_changed_hyperparameters(tmp_path):
    args = make_args(tmp_path)
    model = apply_openfly_lora(TinyActionModel(), args, str(tmp_path / "base"))
    save_openfly_lora(model, tmp_path)
    with pytest.raises(ValueError, match="settings differ"):
        load_openfly_lora(TinyActionModel(), tmp_path, trainable=True, args=make_args(tmp_path, lora_r=4))
    (tmp_path / "non_lora_trainables.bin").unlink()
    with pytest.raises(ValueError, match="missing or empty"):
        read_openfly_lora(tmp_path)


def test_direct_trainer_resume_rejects_changed_history_pooling(tmp_path):
    args = make_args(tmp_path)
    original = apply_openfly_lora(TinyActionModel(), args, str(tmp_path / "base"))
    save_openfly_lora(original, tmp_path)
    for filename in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (tmp_path / filename).write_bytes(b"present")
    changed = TinyActionModel()
    changed.config.history_output_grid_size = 6
    restored = load_openfly_lora(changed, tmp_path, trainable=True, args=args)
    trainer = LLaVATrainer(model=restored, args=args)
    with pytest.raises(ValueError, match="History pooling differs"):
        trainer._load_from_checkpoint(str(tmp_path))


@pytest.mark.parametrize("history_grid", [0, 6])
def test_eval_builder_detects_adapter_without_lora_in_directory_name(tmp_path, monkeypatch, history_grid):
    import llava.model.builder as builder

    class Tokenizer:
        def __len__(self):
            return 16

        def add_tokens(self, *args, **kwargs):
            return 0

    base = TinyActionModel()
    base.config.history_output_grid_size = history_grid
    initial = copy.deepcopy(base.state_dict())
    base.config.vision_tower_cfg = {}
    base.config.mm_use_im_patch_token = False
    model = apply_openfly_lora(base, make_args(tmp_path), str(tmp_path / "base"))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.data.fill_(0.05)
    model.eval()
    features = torch.randn(2, 4)
    expected = model(features=features)["logits"].detach()
    save_openfly_lora(model, tmp_path)
    marker = object()

    def construct(config, **kwargs):
        assert config.resume_path == config._name_or_path == str(tmp_path / "base")
        assert config.history_output_grid_size == history_grid
        restored = TinyActionModel()
        restored.load_state_dict(initial)
        restored.config = config
        restored.tokenizer = Tokenizer()
        restored.vision_tower.image_processor = marker
        for name in ("llm", "vision_tower", *BRANCHES):
            setattr(restored, "get_" + name, lambda name=name: getattr(restored, name))
        restored.resize_token_embeddings = lambda size: None
        return restored

    monkeypatch.setattr(builder, "is_mm_model", lambda path: True)
    monkeypatch.setattr(
        builder.AutoConfig, "from_pretrained", lambda path: PretrainedConfig.from_json_file(tmp_path / "config.json")
    )
    monkeypatch.setattr(builder, "LlavaLlamaModel", construct)
    _, restored, processor, _ = builder.load_pretrained_model(str(tmp_path), "checkpoint-2", device="cpu")
    assert processor is marker
    assert not any("lora_" in name for name, _ in restored.named_parameters())
    # The production loader casts navigation branches to FP16 for inference.
    restored.float()
    torch.testing.assert_close(restored(features=features)["logits"], expected, atol=2e-3, rtol=2e-3)
