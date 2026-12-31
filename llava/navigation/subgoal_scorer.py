"""Frozen SigLIP similarity scorer for current and next subgoals."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image

from .schemas import Subgoal


class SigLIPSubgoalScorer:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        from transformers import AutoModel, AutoProcessor

        model_path = Path(model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(f"SigLIP model directory does not exist: {model_path}")
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).to(self.device).eval()
        self._text_cache: dict[tuple[str, str], torch.Tensor] = {}

    @staticmethod
    def _prompt(subgoal: Subgoal) -> str:
        template = "a photo containing {}" if subgoal.landmark_type == "object" else "a photo of {}"
        return template.format(subgoal.landmark)

    @torch.inference_mode()
    def _text_embedding(self, subgoal: Subgoal) -> torch.Tensor:
        key = (subgoal.landmark_type, subgoal.landmark)
        if key not in self._text_cache:
            inputs = self.processor(text=[self._prompt(subgoal)], padding=True, return_tensors="pt")
            inputs = {name: value.to(self.device) for name, value in inputs.items()}
            feature = self.model.get_text_features(**inputs)
            self._text_cache[key] = F.normalize(feature.float(), dim=-1)[0]
        return self._text_cache[key]

    @torch.inference_mode()
    def score(
        self,
        image: Image.Image,
        current: Subgoal,
        next_subgoal: Optional[Subgoal],
    ) -> tuple[float, Optional[float]]:
        inputs = self.processor(images=[image.convert("RGB")], return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        image_feature = F.normalize(self.model.get_image_features(**inputs).float(), dim=-1)[0]
        current_score = float(torch.dot(image_feature, self._text_embedding(current)).item())
        next_score = None
        if next_subgoal is not None:
            next_score = float(torch.dot(image_feature, self._text_embedding(next_subgoal)).item())
        return current_score, next_score

    @torch.inference_mode()
    def score_all(self, image: Image.Image, subgoals: list[Subgoal] | tuple[Subgoal, ...]) -> list[float]:
        """Score one frame against every subgoal, encoding the image once."""
        if not subgoals:
            raise ValueError("score_all requires at least one subgoal")
        inputs = self.processor(images=[image.convert("RGB")], return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        image_feature = F.normalize(self.model.get_image_features(**inputs).float(), dim=-1)[0]
        return [float(torch.dot(image_feature, self._text_embedding(subgoal)).item()) for subgoal in subgoals]
