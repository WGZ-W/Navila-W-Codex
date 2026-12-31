"""History compression preserves frame masks, gradients and legacy weight shapes."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from llava.constants import IMAGE_TOKEN_INDEX
from llava.model.configuration_llava import LlavaConfig
from llava.model.history_pooling import configure_history_pooling, history_grid_sizes


@pytest.fixture
def history_factory(monkeypatch):
    from llava.model import history_mamba

    class CausalBlock(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.linear = nn.Linear(hidden_size, hidden_size)

        def forward(self, hidden):
            return self.linear(hidden).cumsum(dim=1)

    # Native Mamba CUDA kernels are covered by the separate real GPU probe.
    monkeypatch.setattr(history_mamba, "VisionMambaBlock", CausalBlock)

    def create(grid=0):
        return history_mamba.HistoryMamba(
            num_frames=3, image_size=8, patch_size=2, hidden_size=8, depth=2, output_grid_size=grid
        )

    return create


def test_legacy_output_and_state_dict_stay_identical_when_pooling_is_disabled(history_factory):
    original = history_factory()
    identity_grid = history_factory(4)
    identity_grid.load_state_dict(original.state_dict(), strict=True)
    images = torch.randn(2, 3, 3, 8, 8)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    assert torch.equal(original(images, mask), identity_grid(images, mask))
    assert original(images, mask).shape == (2, 48, 8)
    compressed = history_factory(2)
    compressed.load_state_dict(original.state_dict(), strict=True)
    assert list(compressed.state_dict()) == list(original.state_dict())


def test_pooling_is_spatial_per_frame_and_keeps_invalid_frames_zero(history_factory):
    original, compressed = history_factory(), history_factory(2)
    compressed.load_state_dict(original.state_dict())
    images = torch.randn(2, 3, 3, 8, 8)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    full = original(images, mask).reshape(6, 4, 4, 8).permute(0, 3, 1, 2)
    expected = F.adaptive_avg_pool2d(full, 2).permute(0, 2, 3, 1).reshape(2, 12, 8)
    actual = compressed(images, mask)
    torch.testing.assert_close(actual, expected)
    assert not actual[0, 4:8].any() and not actual[1].any()
    assert compressed.num_patches_per_frame == 16 and compressed.num_output_patches_per_frame == 4


def test_compression_remains_causal_across_history_frames_and_differentiable(history_factory):
    model = history_factory(2)
    images = torch.randn(1, 3, 3, 8, 8, requires_grad=True)
    expected = model(images)
    changed = images.detach().clone()
    changed[:, 1:] += 5
    torch.testing.assert_close(model(changed)[:, :4], expected[:, :4], rtol=0, atol=0)
    (expected * torch.randn_like(expected)).sum().backward()
    assert images.grad is not None and torch.isfinite(images.grad).all() and images.grad.abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("grid", [-1, 5, 1.5, True])
def test_invalid_grids_are_rejected(history_factory, grid):
    with pytest.raises(ValueError, match="history_output_grid_size"):
        history_factory(grid)


def test_config_inherits_saved_pooling_and_requires_new_optimizer_for_changes(tmp_path):
    config = LlavaConfig(history_image_size=384, history_patch_size=32)
    configure_history_pooling(config)
    assert config.history_output_grid_size == 0
    configure_history_pooling(config, 6)
    config.save_pretrained(tmp_path)
    restored = LlavaConfig.from_pretrained(tmp_path)
    configure_history_pooling(restored, resuming=True)
    assert history_grid_sizes(restored) == (12, 6)
    configure_history_pooling(restored, 6, resuming=True)
    with pytest.raises(ValueError, match="restoring an optimizer"):
        configure_history_pooling(restored, 0, resuming=True)
    configure_history_pooling(restored, 0)  # Explicit warm start into a new experiment.
    assert restored.history_output_grid_size == 0


def test_pooled_multimodal_injection_removes_padding_after_biased_projection(history_factory):
    from llava.model.llava_arch import LlavaMetaForCausalLM

    class Policy(nn.Module, LlavaMetaForCausalLM):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.llm = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=16,
                    hidden_size=8,
                    intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
            )
            self.history_mamba = history_factory(2)
            self.history_projector = nn.Linear(8, 8)
            self.action_head = nn.Linear(8, 8)
            self.device = torch.device("cpu")

        def get_vision_tower(self):
            return object()

        def get_history_mamba(self):
            return self.history_mamba

        def get_history_projector(self):
            return self.history_projector

        def encode_images(self, images):
            return torch.ones(images.shape[0], 2, 8)

    policy = Policy()
    with torch.no_grad():
        policy.history_projector.bias.fill_(2)
    ids = torch.tensor([[1, IMAGE_TOKEN_INDEX, 2], [1, IMAGE_TOKEN_INDEX, 3]])
    history = torch.randn(2, 3, 3, 8, 8)
    mask = torch.tensor([[True, False, False], [False, False, False]])
    _, _, attention, _, embeddings, _ = policy.prepare_inputs_labels_for_multimodal(
        ids, None, torch.ones_like(ids, dtype=torch.bool), None, None, torch.zeros(2, 3, 8, 8), history, mask
    )
    assert attention.sum(-1).tolist() == [8, 4]  # Two text, two current, four valid history tokens.
    output = policy.llm.model(inputs_embeds=embeddings, attention_mask=attention).last_hidden_state
    positions = attention.long().sum(-1) - 1
    logits = policy.action_head(output[torch.arange(2), positions])
    F.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert policy.history_projector.weight.grad.abs().sum() > 0
    assert policy.history_mamba.patch_embed.weight.grad.abs().sum() > 0
