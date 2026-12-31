"""Compact map-style full-instruction AirVLN action supervision."""

import bisect
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from llava.constants import IGNORE_INDEX
from llava.data.airvln_prepare import validate_dataset_name
from llava.data.openfly import _empty_history_pixels
from llava.mm_utils import process_images
from llava.model.action_head import format_navigation_action_prompt
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation


def recent_history_indices(step, capacity=4):
    if step < 0 or capacity <= 0:
        raise ValueError("Invalid step or history capacity")
    return list(range(max(0, step - capacity), step))


def validate_partitions(train, dev, *, expected_variant=None):
    train_ids = {row["trajectory_id"] for row in train.trajectories}
    dev_ids = {row["trajectory_id"] for row in dev.trajectories}
    if train_ids & dev_ids:
        raise ValueError("Train/dev trajectory leakage")
    # Manifests exported before variants were introduced used standard AerialVLN.
    train_variant = validate_dataset_name(train.meta.get("dataset_variant", "aerialvln"))
    dev_variant = validate_dataset_name(dev.meta.get("dataset_variant", "aerialvln"))
    if train_variant != dev_variant:
        raise ValueError(f"Train/dev dataset variants differ: {train_variant} and {dev_variant}")
    if expected_variant is not None and train_variant != validate_dataset_name(expected_variant):
        raise ValueError(f"Expected {expected_variant} manifests, found {train_variant}")
    if (
        train.meta["partition"] != "train"
        or dev.meta["partition"] != "dev"
        or any(
            train.meta.get(key) != dev.meta.get(key)
            for key in ("dataset_id", "seed", "dev_fraction", "rgb_order", "frame_source")
        )
    ):
        raise ValueError("Train/dev manifests have incompatible provenance")


def validate_complete_coverage(train, dev):
    """Require the complete compatible source cohort for a formal baseline."""
    from llava.data.airvln_prepare import digest

    validate_partitions(train, dev)
    coverage = train.meta.get("coverage", {})
    rows = train.trajectories + dev.trajectories
    ids = {row["trajectory_id"] for row in rows}
    if (
        coverage != dev.meta.get("coverage", {})
        or coverage.get("complete") is not True
        or coverage.get("eligible_trajectories") != len(ids)
        or coverage.get("selected_trajectories") != len(ids)
        or coverage.get("eligible_ids_sha256") != digest(sorted(ids))
        or len(ids) != len(rows)
    ):
        raise ValueError(
            "Formal AirVLN training requires complete compatible train coverage. "
            "Prepare with --require-complete and fill missing frames; do not use smoke8 or a partial RGB subset."
        )


def validate_collected_coverage(train, dev):
    """Accept an audited cache-only snapshot even when source coverage is partial."""
    from llava.data.airvln_prepare import digest

    validate_partitions(train, dev)
    coverage = train.meta.get("coverage", {})
    rows = train.trajectories + dev.trajectories
    ids = {row["trajectory_id"] for row in rows}
    eligible = coverage.get("eligible_trajectories")
    if (
        coverage != dev.meta.get("coverage", {})
        or coverage.get("preparation_policy") != "collected_only"
        or not isinstance(eligible, int)
        or eligible < len(ids)
        or coverage.get("scanned_eligible_trajectories") != eligible
        or coverage.get("selected_trajectories") != len(ids)
        or coverage.get("selected_ids_sha256") != digest(sorted(ids))
        or len(ids) != len(rows)
    ):
        raise ValueError(
            "Formal AirVLN training requires an audited collected-data snapshot. "
            "Run prepare_airvln_full_training.sh to scan all existing caches; missing trajectories may be excluded."
        )


class AirVLNActionDataset(Dataset):
    def __init__(self, data_path, image_folder, tokenizer, data_args, training_args=None):
        self.path = Path(data_path).resolve()
        with self.path.open() as handle:
            payload = json.load(handle)
        self.meta = payload["metadata"]
        if (
            self.meta.get("schema_version") != 1
            or self.meta.get("source_split") != "train"
            or self.meta.get("action_space") != "airvln"
            or self.meta.get("history") != "recent"
            or self.meta.get("rgb_order") not in ("RGB", "BGR")
            or self.meta.get("partition") not in ("train", "dev")
        ):
            raise ValueError("Require prepared AirVLN train-source native8/recent manifest")
        if getattr(data_args, "enable_igks", False) or getattr(data_args, "igks_mode", None) not in (None, "disabled"):
            raise ValueError("AirVLN baseline uses causal recent history, not IGKS")
        self.root = self.path.parent
        self.tokenizer, self.data_args = tokenizer, data_args
        self.capacity = int(data_args.history_num_frames)
        if self.capacity <= 0:
            raise ValueError("History capacity must be positive")
        self.trajectories = payload["trajectories"]
        self.records, self.ends = [], []
        total = 0
        for trajectory in self.trajectories:
            actions = trajectory["actions"]
            if (
                not actions
                or actions[-1] != 0
                or 0 in actions[:-1]
                or any(type(a) is not int or not 0 <= a < 8 for a in actions)
            ):
                raise ValueError("AirVLN actions must be native 0..7 with a single terminal STOP")
            for episode in trajectory["episodes"]:
                self.records.append((trajectory, episode))
                total += len(actions)
                self.ends.append(total)
        if not total:
            raise ValueError("Empty AirVLN manifest")

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record = bisect.bisect_right(self.ends, index)
        step = index - (self.ends[record - 1] if record else 0)
        trajectory, episode = self.records[record]
        return trajectory, episode, step

    def frame(self, trajectory, step):
        path = (self.root / trajectory["frame_dir"] / f"{step:06d}.png").resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Frame escapes prepared dataset: {path}")
        with Image.open(path) as image:
            return image.convert("RGB")

    def __getitem__(self, index):
        trajectory, episode, step = self.locate(index)
        current = self.frame(trajectory, step)
        history = [self.frame(trajectory, t) for t in recent_history_indices(step, self.capacity)]
        mask = [True] * len(history) + [False] * (self.capacity - len(history))
        pixels = _empty_history_pixels(self.data_args.image_processor, self.capacity)
        if history:
            valid = self.data_args.image_processor.preprocess(history, return_tensors="pt")["pixel_values"]
            pixels[: len(valid)] = valid
        conversation = [
            {"from": "human", "value": [current, format_navigation_action_prompt(episode["instruction"], "airvln")]}
        ]
        media = extract_media(conversation, self.data_args)
        tokens = tokenize_conversation(conversation, self.tokenizer, add_generation_prompt=True)
        return {
            "input_ids": tokens,
            "labels": torch.full_like(tokens, IGNORE_INDEX),
            "image": process_images(media["image"], self.data_args.image_processor, self.data_args),
            "history_images": pixels,
            "history_valid_mask": torch.tensor(mask),
            "action_labels": torch.tensor(trajectory["actions"][step], dtype=torch.long),
        }
