"""Small temporal classifier for learned subgoal-completion decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


FEATURE_NAMES = (
    "score_current",
    "score_delta",
    "peak_drop",
    "score_next",
    "next_margin",
    "active_progress",
    "is_final",
    "has_next",
)


@dataclass(frozen=True)
class CompletionClassifierConfig:
    num_actions: int = 10
    action_embedding_dim: int = 16
    feature_hidden_size: int = 64
    recurrent_hidden_size: int = 64
    dropout: float = 0.1


class SubgoalCompletionClassifier(nn.Module):
    def __init__(self, config: CompletionClassifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or CompletionClassifierConfig()
        self.start_action_id = self.config.num_actions
        self.action_embedding = nn.Embedding(self.config.num_actions + 1, self.config.action_embedding_dim)
        self.feature_encoder = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES) + self.config.action_embedding_dim, self.config.feature_hidden_size),
            nn.ReLU(),
            nn.LayerNorm(self.config.feature_hidden_size),
        )
        self.gru = nn.GRU(
            self.config.feature_hidden_size,
            self.config.recurrent_hidden_size,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.config.recurrent_hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        numeric_features: torch.Tensor,
        actions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if numeric_features.ndim != 3 or numeric_features.shape[-1] != len(FEATURE_NAMES):
            raise ValueError(f"numeric_features must have shape [B,T,{len(FEATURE_NAMES)}]")
        if actions.shape != numeric_features.shape[:2]:
            raise ValueError("actions must have shape [B,T]")
        encoded = self.feature_encoder(
            torch.cat((numeric_features, self.action_embedding(actions.long())), dim=-1)
        )
        if lengths is not None:
            if hidden is not None:
                raise ValueError("lengths and an online hidden state cannot be used together")
            packed = pack_padded_sequence(encoded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, next_hidden = self.gru(packed)
            last = next_hidden[-1]
        else:
            output, next_hidden = self.gru(encoded, hidden)
            last = output[:, -1]
        return self.head(last).squeeze(-1), next_hidden

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 1,
                "model_type": "temporal_gru",
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "SubgoalCompletionClassifier":
        checkpoint = torch.load(Path(path), map_location=device)
        if checkpoint.get("format_version") != 1:
            raise ValueError("unsupported completion-classifier checkpoint format")
        model = cls(CompletionClassifierConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device).eval()


@dataclass(frozen=True)
class DillmMFDConfig:
    """OpenFly feature dimensions for a DILLM-style single-step MFD."""

    num_actions: int = 10
    action_embedding_dim: int = 16
    hidden_size: int = 64
    dropout: float = 0.0


class DillmStyleMFDClassifier(nn.Module):
    """Single-observation MLP adapted from DILLM's published MFD.

    OpenFly does not expose DILLM's 36-view scene/object distributions. This
    adaptation fuses the same eight causal scalar alignment/progress features
    and action embedding used by the temporal baseline, without recurrent
    state, and retains DILLM's Linear -> ReLU -> Linear structure.
    """

    def __init__(self, config: DillmMFDConfig | None = None) -> None:
        super().__init__()
        self.config = config or DillmMFDConfig()
        self.action_embedding = nn.Embedding(
            self.config.num_actions + 1, self.config.action_embedding_dim
        )
        input_size = len(FEATURE_NAMES) + self.config.action_embedding_dim
        self.discriminator = nn.Sequential(
            nn.Linear(input_size, self.config.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_size, 1),
        )

    def forward(
        self,
        numeric_features: torch.Tensor,
        actions: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, None]:
        if hidden is not None:
            raise ValueError("DILLM-style MFD has no recurrent hidden state")
        if numeric_features.ndim == 2:
            numeric_features = numeric_features.unsqueeze(1)
        if numeric_features.ndim != 3 or numeric_features.shape[-1] != len(FEATURE_NAMES):
            raise ValueError(f"numeric_features must have shape [B,T,{len(FEATURE_NAMES)}]")
        if actions.ndim == 1:
            actions = actions.unsqueeze(1)
        if actions.shape != numeric_features.shape[:2]:
            raise ValueError("actions must have shape [B,T]")

        if lengths is None:
            last_indices = torch.full(
                (numeric_features.shape[0],),
                numeric_features.shape[1] - 1,
                dtype=torch.long,
                device=numeric_features.device,
            )
        else:
            last_indices = lengths.to(numeric_features.device, dtype=torch.long) - 1
            if last_indices.shape != (numeric_features.shape[0],) or (last_indices < 0).any():
                raise ValueError("lengths must provide one positive sequence length per sample")

        batch_indices = torch.arange(numeric_features.shape[0], device=numeric_features.device)
        current_features = numeric_features[batch_indices, last_indices]
        current_actions = actions.to(numeric_features.device)[batch_indices, last_indices].long()
        fused_features = torch.cat(
            (current_features, self.action_embedding(current_actions)), dim=-1
        )
        logits = self.discriminator(fused_features).squeeze(-1)
        return logits, None

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 1,
                "model_type": "dillm_style_mfd_openfly",
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "DillmStyleMFDClassifier":
        checkpoint = torch.load(Path(path), map_location=device)
        if checkpoint.get("format_version") != 1:
            raise ValueError("unsupported DILLM-style MFD checkpoint format")
        if checkpoint.get("model_type") != "dillm_style_mfd_openfly":
            raise ValueError("checkpoint is not a DILLM-style OpenFly MFD model")
        model = cls(DillmMFDConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device).eval()


class CompletionFeatureTracker:
    """Construct causal features and retain only current-subgoal statistics.

    Optional elapsed_steps uses a caller's execution clock. Omit it to retain
    the original per-observation counter used by training and OpenFly.
    """

    def reset(self) -> None:
        self.previous_score: Optional[float] = None
        self.peak_score = float("-inf")
        self.active_steps = 0

    def __init__(self) -> None:
        self.reset()

    def step(
        self,
        score_current: float,
        score_next: Optional[float],
        is_final: bool,
        max_steps: int,
        elapsed_steps: Optional[int] = None,
    ) -> tuple[float, ...]:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if elapsed_steps is not None:
            if isinstance(elapsed_steps, bool) or not isinstance(elapsed_steps, int) or elapsed_steps < 0:
                raise ValueError("elapsed_steps must be a nonnegative integer")
            if self.previous_score is not None and elapsed_steps <= self.active_steps:
                raise ValueError("elapsed_steps must advance before another completion observation")
        score_current = float(score_current)
        delta = 0.0 if self.previous_score is None else score_current - self.previous_score
        self.peak_score = max(self.peak_score, score_current)
        peak_drop = self.peak_score - score_current
        has_next = score_next is not None
        normalized_next = float(score_next) if has_next else 0.0
        margin = normalized_next - score_current if has_next else 0.0
        self.active_steps = self.active_steps + 1 if elapsed_steps is None else elapsed_steps
        progress = min(self.active_steps / max_steps, 2.0)
        self.previous_score = score_current
        return (
            score_current,
            delta,
            peak_drop,
            normalized_next,
            margin,
            progress,
            float(is_final),
            float(has_next),
        )


@dataclass(frozen=True)
class CompletionDecision:
    probability: float
    confirmed: bool
    timed_out: bool
    active_steps: int


class LearnedCompletionController:
    """Run the GRU online and apply minimum-step and consecutive-frame guards."""

    def __init__(
        self,
        model: SubgoalCompletionClassifier,
        threshold: float = 0.7,
        confirmation_frames: int = 2,
        min_steps: int = 3,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("completion threshold must be in [0, 1]")
        if confirmation_frames <= 0 or min_steps <= 0:
            raise ValueError("confirmation_frames and min_steps must be positive")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.threshold = threshold
        self.confirmation_frames = confirmation_frames
        self.min_steps = min_steps
        self.tracker = CompletionFeatureTracker()
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        self.hidden: Optional[torch.Tensor] = None
        self.confirmation_count = 0

    @torch.inference_mode()
    def observe(
        self,
        score_current: float,
        score_next: Optional[float],
        action_id: int,
        is_final: bool,
        max_steps: int,
        elapsed_steps: Optional[int] = None,
    ) -> CompletionDecision:
        if not 0 <= action_id <= self.model.config.num_actions:
            raise ValueError(f"action_id must be in [0, {self.model.config.num_actions}]")
        features = self.tracker.step(score_current, score_next, is_final, max_steps, elapsed_steps=elapsed_steps)
        feature_tensor = torch.tensor(features, dtype=torch.float32, device=self.device).view(1, 1, -1)
        action_tensor = torch.tensor([[action_id]], dtype=torch.long, device=self.device)
        logits, self.hidden = self.model(feature_tensor, action_tensor, hidden=self.hidden)
        probability = float(torch.sigmoid(logits)[0].item())
        eligible = self.tracker.active_steps >= self.min_steps
        self.confirmation_count = self.confirmation_count + 1 if eligible and probability >= self.threshold else 0
        return CompletionDecision(
            probability=probability,
            confirmed=self.confirmation_count >= self.confirmation_frames,
            timed_out=self.tracker.active_steps >= max_steps,
            active_steps=self.tracker.active_steps,
        )
