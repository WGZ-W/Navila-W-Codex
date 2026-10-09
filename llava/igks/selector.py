"""Complete instruction-guided keyframe selection (IGKS).

The selector exposes both an online episode API (``reset``/``update``) and a
stateless training API (``select``).  Both APIs execute exactly the same
chronological memory update rule.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


@dataclass
class IGKSConfig:
    capacity: int = 4
    threshold_scale: float = 0.5
    redundancy_threshold: float = 0.9
    spacy_model: str = "en_core_web_sm"
    bert_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert"
    noun_classifier_path: str = (
        "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert/bert_scene_object_classifier.pt"
    )
    siglip_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224"
    detector_model_path: str = "/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt"
    detector_confidence: float = 0.25
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("IGKS capacity must be positive")
        if self.threshold_scale < 0:
            raise ValueError("IGKS threshold_scale must be non-negative")
        if not -1.0 <= self.redundancy_threshold <= 1.0:
            raise ValueError("IGKS redundancy_threshold must be in [-1, 1]")


@dataclass
class KeyframeRecord:
    frame: Image.Image
    frame_index: int
    image_embedding: torch.Tensor
    relevance_score: float


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.count) if self.count else 0.0

    def threshold(self, scale: float) -> float:
        return self.mean + scale * self.std

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)


class _BertSceneObjectClassifier(nn.Module):
    """BERT + 768->256->2 MLP used by the Journal implementation."""

    def __init__(self, bert: nn.Module) -> None:
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(
            nn.Linear(bert.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.classifier(self.dropout(hidden))


@dataclass
class _Noun:
    text: str
    noun_type: str
    embedding: torch.Tensor


class IGKSSelector:
    """Select and update a fixed-capacity, instruction-conditioned memory."""

    def __init__(self, config: Optional[IGKSConfig] = None) -> None:
        from transformers import AutoModel, AutoProcessor, BertModel, BertTokenizer

        self.config = config or IGKSConfig()
        self.device = torch.device(self.config.device)

        try:
            import spacy
        except ImportError as error:
            raise ImportError("Full IGKS requires spaCy and the en_core_web_sm model") from error
        try:
            self.nlp = spacy.load(self.config.spacy_model)
        except OSError as error:
            raise OSError(
                f"Cannot load spaCy model {self.config.spacy_model!r}; "
                f"install it with: python -m spacy download {self.config.spacy_model}"
            ) from error

        self.noun_tokenizer = BertTokenizer.from_pretrained(self.config.bert_model_path)
        bert = BertModel.from_pretrained(self.config.bert_model_path)
        self.noun_classifier = _BertSceneObjectClassifier(bert)
        classifier_path = Path(self.config.noun_classifier_path)
        if not classifier_path.is_file():
            raise FileNotFoundError(f"IGKS noun classifier not found: {classifier_path}")
        state_dict = torch.load(classifier_path, map_location="cpu")
        self.noun_classifier.load_state_dict(state_dict)
        self.noun_classifier.to(self.device).eval()

        self.processor = AutoProcessor.from_pretrained(self.config.siglip_model_path)
        self.embedding_model = AutoModel.from_pretrained(self.config.siglip_model_path)
        self.embedding_model.to(self.device).eval()

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError("Full IGKS requires ultralytics for object-region detection") from error
        detector_path = Path(self.config.detector_model_path)
        if not detector_path.is_file():
            raise FileNotFoundError(f"IGKS detector checkpoint not found: {detector_path}")
        self.detector = YOLO(str(detector_path))

        self._instruction: Optional[str] = None
        self._nouns: List[_Noun] = []
        self._statistics: List[_RunningStats] = []
        self._records: List[KeyframeRecord] = []

    @staticmethod
    def _normalize(features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features.float(), dim=-1).cpu()

    @torch.inference_mode()
    def _encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(text=list(texts), padding=True, truncation=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return self._normalize(self.embedding_model.get_text_features(**inputs))

    @torch.inference_mode()
    def _encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        rgb_images = [image.convert("RGB") for image in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return self._normalize(self.embedding_model.get_image_features(**inputs))

    def _extract_noun_phrases(self, instruction: str) -> List[str]:
        doc = self.nlp(instruction)
        phrases: List[str] = []
        seen = set()
        for chunk in doc.noun_chunks:
            phrase = re.sub(r"\s+", " ", chunk.text.strip().lower())
            if not phrase or len(phrase.split()) > 5 or phrase in seen:
                continue
            if chunk.root.pos_ not in {"NOUN", "PROPN"}:
                continue
            seen.add(phrase)
            phrases.append(phrase)
        for entity in doc.ents:
            if entity.label_ not in {"LOC", "GPE", "FAC", "PRODUCT", "ORG", "PERSON", "WORK_OF_ART"}:
                continue
            phrase = re.sub(r"\s+", " ", entity.text.strip().lower())
            if phrase and phrase not in seen:
                seen.add(phrase)
                phrases.append(phrase)
        # Keeping a semantic fallback makes navigation robust to imperative
        # instructions for which the parser returns no noun chunk.
        return phrases or [instruction.strip()]

    @torch.inference_mode()
    def _classify_nouns(self, phrases: Sequence[str]) -> List[str]:
        inputs = self.noun_tokenizer(
            list(phrases),
            max_length=32,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        logits = self.noun_classifier(
            input_ids=inputs["input_ids"].to(self.device),
            attention_mask=inputs["attention_mask"].to(self.device),
        )
        # The supplied classifier was trained with 0=object and 1=scene.
        return ["scene" if label == 1 else "object" for label in logits.argmax(dim=-1).tolist()]

    def reset(self, instruction: str) -> None:
        """Start a new episode and cache instruction-dependent features."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("IGKS requires a non-empty instruction")
        phrases = self._extract_noun_phrases(instruction)
        noun_types = self._classify_nouns(phrases)
        embeddings = self._encode_text(phrases)
        self._instruction = instruction.strip()
        self._nouns = [
            _Noun(text=text, noun_type=noun_type, embedding=embedding)
            for text, noun_type, embedding in zip(phrases, noun_types, embeddings)
        ]
        self._statistics = [_RunningStats() for _ in self._nouns]
        self._records = []

    def _detect_crops(self, frame: Image.Image) -> List[Image.Image]:
        image = np.asarray(frame.convert("RGB"))
        results = self.detector.predict(
            source=image,
            conf=self.config.detector_confidence,
            verbose=False,
            device=str(self.device),
        )
        crops: List[Image.Image] = []
        height, width = image.shape[:2]
        if not results or results[0].boxes is None:
            return crops
        for box in results[0].boxes.xyxy.detach().cpu().tolist():
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 - x1 > 5 and y2 - y1 > 5:
                crops.append(Image.fromarray(image[y1:y2, x1:x2]).convert("RGB"))
        return crops

    def _score_frames(self, frames: Sequence[Image.Image]) -> List[Tuple[torch.Tensor, List[float]]]:
        """Batch SigLIP work while retaining one score vector per frame."""
        if not frames:
            return []
        image_embeddings = self._encode_images(frames)
        crop_lists = (
            [self._detect_crops(frame) for frame in frames]
            if any(noun.noun_type == "object" for noun in self._nouns)
            else [[] for _ in frames]
        )
        flat_crops = [crop for crops in crop_lists for crop in crops]
        flat_crop_embeddings = self._encode_images(flat_crops) if flat_crops else None
        output: List[Tuple[torch.Tensor, List[float]]] = []
        crop_offset = 0
        for image_embedding, crops in zip(image_embeddings, crop_lists):
            crop_count = len(crops)
            crop_embeddings = (
                flat_crop_embeddings[crop_offset : crop_offset + crop_count]
                if flat_crop_embeddings is not None and crop_count
                else None
            )
            crop_offset += crop_count
            scores: List[float] = []
            for noun in self._nouns:
                if noun.noun_type == "scene":
                    score = torch.dot(noun.embedding, image_embedding).item()
                elif crop_embeddings is not None:
                    score = torch.matmul(crop_embeddings, noun.embedding).max().item()
                else:
                    score = 0.0
                scores.append(float(score))
            output.append((image_embedding, scores))
        return output

    def _score_frame(self, frame: Image.Image) -> Tuple[torch.Tensor, List[float]]:
        return self._score_frames([frame])[0]

    @property
    def records(self) -> Tuple[KeyframeRecord, ...]:
        return tuple(sorted(self._records, key=lambda record: record.frame_index))

    def get_memory(self) -> Tuple[List[Image.Image], List[bool]]:
        """Return chronological frames and a capacity-sized validity mask."""
        records = self.records
        frames = [record.frame for record in records]
        mask = [True] * len(frames) + [False] * (self.config.capacity - len(frames))
        return frames, mask

    def _update_scored(
        self,
        frame: Image.Image,
        frame_index: int,
        image_embedding: torch.Tensor,
        scores: Sequence[float],
    ) -> bool:
        thresholds = [stats.threshold(self.config.threshold_scale) for stats in self._statistics]
        # The first observation bootstraps each running distribution.
        is_candidate = any(
            stats.count == 0 or score > threshold
            for score, threshold, stats in zip(scores, thresholds, self._statistics)
        )
        for stats, score in zip(self._statistics, scores):
            stats.update(score)
        if not is_candidate:
            return False

        relevance = max(scores)
        candidate = KeyframeRecord(frame.copy(), int(frame_index), image_embedding, relevance)

        if self._records:
            similarities = [torch.dot(image_embedding, record.image_embedding).item() for record in self._records]
            redundant_index = int(np.argmax(similarities))
            if similarities[redundant_index] > self.config.redundancy_threshold:
                if relevance > self._records[redundant_index].relevance_score:
                    self._records[redundant_index] = candidate
                    return True
                return False

        if len(self._records) < self.config.capacity:
            self._records.append(candidate)
            return True

        weakest_index = min(range(len(self._records)), key=lambda index: self._records[index].relevance_score)
        if relevance > self._records[weakest_index].relevance_score:
            self._records[weakest_index] = candidate
            return True
        return False

    def update(self, frame: Image.Image, frame_index: int) -> bool:
        """Process one arriving frame and update the online keyframe memory."""
        if self._instruction is None:
            raise RuntimeError("Call reset(instruction) before updating IGKS")
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(np.asarray(frame)).convert("RGB")
        else:
            frame = frame.convert("RGB")
        image_embedding, scores = self._score_frame(frame)
        return self._update_scored(frame, frame_index, image_embedding, scores)

    def select(
        self,
        instruction: str,
        frames: Sequence[Image.Image],
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Image.Image], List[bool], List[int], List[float]]:
        """Run the online rule locally over one training sample's history."""
        if frame_indices is None:
            frame_indices = list(range(len(frames)))
        if len(frame_indices) != len(frames):
            raise ValueError("frame_indices and frames must have the same length")
        self.reset(instruction)
        rgb_frames = [
            frame.convert("RGB") if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame)).convert("RGB")
            for frame in frames
        ]
        scored_frames = self._score_frames(rgb_frames)
        for frame, frame_index, (image_embedding, scores) in zip(rgb_frames, frame_indices, scored_frames):
            self._update_scored(frame, int(frame_index), image_embedding, scores)
        records = self.records
        images, mask = self.get_memory()
        return (
            images,
            mask,
            [record.frame_index for record in records],
            [record.relevance_score for record in records],
        )
