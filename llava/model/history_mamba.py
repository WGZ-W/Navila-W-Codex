"""Journal-style temporal visual encoder for OpenFly history frames."""

from types import SimpleNamespace
from typing import Optional

import torch
from mamba_ssm import Mamba
from torch import nn
from torch.nn import functional as F

from llava.model.history_pooling import history_grid_sizes


class VisionMambaBlock(nn.Module):
    def __init__(self, hidden_size: int, state_size: int = 16, conv_size: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.mamba = Mamba(
            d_model=hidden_size,
            d_state=state_size,
            d_conv=conv_size,
            expand=expand,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mamba(hidden_states)


class HistoryMamba(nn.Module):
    """Encode a fixed sequence of resized history frames into patch tokens.

    This follows Journal's dual-stream design: current-frame visual tokens are
    produced by NaVILA's existing vision tower, while past frames pass through
    this independent patch-embedding and Mamba stream.
    """

    def __init__(
        self,
        num_frames: int = 4,
        image_size: int = 384,
        patch_size: int = 32,
        hidden_size: int = 768,
        depth: int = 4,
        dtype: Optional[torch.dtype] = None,
        output_grid_size: int = 0,
    ) -> None:
        super().__init__()
        self.input_grid_size, self.output_grid_size = history_grid_sizes(
            SimpleNamespace(
                history_image_size=image_size, history_patch_size=patch_size, history_output_grid_size=output_grid_size
            )
        )
        self.num_frames = num_frames
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_patches_per_frame = self.input_grid_size**2
        self.num_output_patches_per_frame = self.output_grid_size**2
        module_dtype = dtype or torch.float32

        self.patch_embed = nn.Conv2d(
            3,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            dtype=module_dtype,
        )
        self.position_embedding = nn.Parameter(
            torch.randn(1, num_frames * self.num_patches_per_frame, hidden_size, dtype=module_dtype)
        )
        self.blocks = nn.ModuleList([VisionMambaBlock(hidden_size) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_size, dtype=module_dtype)

    def forward(self, images: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(f"Expected history images [B,T,3,H,W], received {tuple(images.shape)}")
        batch_size, num_frames, channels, height, width = images.shape
        if num_frames != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} history frames, received {num_frames}")
        if channels != 3 or (height, width) != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected history frames [B,{self.num_frames},3,{self.image_size},{self.image_size}], "
                f"received {tuple(images.shape)}"
            )

        if valid_mask is None:
            valid_mask = torch.ones(batch_size, num_frames, dtype=torch.bool, device=images.device)
        else:
            valid_mask = valid_mask.to(device=images.device, dtype=torch.bool)
            if tuple(valid_mask.shape) != (batch_size, num_frames):
                raise ValueError(
                    f"Expected history valid mask [{batch_size},{num_frames}], received {tuple(valid_mask.shape)}"
                )
        # Valid frames are packed first.  Clearing trailing padding before the
        # causal Mamba scan prevents it from changing any valid-frame state.
        images = images * valid_mask[:, :, None, None, None].to(dtype=images.dtype)

        images = images.reshape(batch_size * num_frames, channels, height, width)
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        patches = patches.reshape(batch_size, num_frames * self.num_patches_per_frame, self.hidden_size)
        hidden_states = patches + self.position_embedding.to(dtype=patches.dtype)
        patch_mask = valid_mask.repeat_interleave(self.num_patches_per_frame, dim=1)
        hidden_states = hidden_states * patch_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * patch_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
        if self.output_grid_size != self.input_grid_size:
            # Pool each frame independently, after causal encoding and before
            # projection into the LLM. Parameter shapes and frame count stay fixed.
            spatial = hidden_states.reshape(batch_size * num_frames, self.input_grid_size, self.input_grid_size, -1)
            spatial = F.adaptive_avg_pool2d(spatial.permute(0, 3, 1, 2), self.output_grid_size)
            hidden_states = spatial.permute(0, 2, 3, 1).reshape(
                batch_size, num_frames * self.num_output_patches_per_frame, -1
            )
            output_mask = valid_mask.repeat_interleave(self.num_output_patches_per_frame, dim=1)
            hidden_states = hidden_states * output_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
        return hidden_states

    def extra_repr(self):
        return f"frames={self.num_frames}, input_grid={self.input_grid_size}, output_grid={self.output_grid_size}"


def build_history_mamba(config, checkpoint_path: Optional[str] = None) -> HistoryMamba:
    dtype = getattr(config, "model_dtype", "torch.float16")
    dtype = eval(dtype) if isinstance(dtype, str) else dtype
    if getattr(config, "trainable_params_fp32", False) and getattr(config, "tune_history_mamba", False):
        # In particular, do not round Mamba's A_log and D master parameters.
        # CUDA AMP handles low-precision activations in the fused Mamba kernel.
        dtype = torch.float32
    model = HistoryMamba(
        num_frames=getattr(config, "history_num_frames", 4),
        image_size=getattr(config, "history_image_size", 384),
        patch_size=getattr(config, "history_patch_size", 32),
        hidden_size=getattr(config, "history_hidden_size", 768),
        depth=getattr(config, "history_depth", 4),
        dtype=dtype,
        output_grid_size=getattr(config, "history_output_grid_size", 0) or 0,
    )
    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
    return model.to(dtype=dtype)
