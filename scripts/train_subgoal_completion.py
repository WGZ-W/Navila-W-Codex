#!/usr/bin/env python3
"""Train the temporal subgoal-completion classifier from step-level JSONL.

Each line must contain episode_id, subgoal_id, step_index, score_current,
score_next (number or null), action_id, is_final, max_steps, and label. Soft
labels and optional label_weight fields are supported for OT pseudo-labels.
Episodes, rather than individual windows, are assigned to train/validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from llava.navigation.completion_classifier import (
    CompletionClassifierConfig,
    CompletionFeatureTracker,
    DillmMFDConfig,
    DillmStyleMFDClassifier,
    FEATURE_NAMES,
    SubgoalCompletionClassifier,
)


REQUIRED_FIELDS = {
    "episode_id",
    "subgoal_id",
    "step_index",
    "score_current",
    "score_next",
    "action_id",
    "is_final",
    "max_steps",
    "label",
}


def _validation_episode(episode_id: str, validation_fraction: float) -> bool:
    bucket = int(hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < validation_fraction


def load_sequences(path: Path, max_length: int, validation_fraction: float):
    groups = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            missing = REQUIRED_FIELDS - set(item)
            if missing:
                raise ValueError(f"line {line_number} is missing fields: {sorted(missing)}")
            episode_id = str(item["episode_id"])
            groups[(episode_id, str(item["subgoal_id"]))].append(item)

    train, validation = [], []
    for (episode_id, _), rows in groups.items():
        rows.sort(key=lambda item: int(item["step_index"]))
        tracker = CompletionFeatureTracker()
        features, actions, labels, weights = [], [], [], []
        for row in rows:
            action_id = int(row["action_id"])
            if not 0 <= action_id < 10:
                raise ValueError(f"invalid action_id={action_id} in episode {episode_id}")
            label = float(row["label"])
            label_weight = float(row.get("label_weight", 1.0))
            if not 0.0 <= label <= 1.0:
                raise ValueError(f"label must be in [0, 1] in episode {episode_id}")
            if not torch.isfinite(torch.tensor(label_weight)) or label_weight <= 0:
                raise ValueError(f"label_weight must be finite and positive in episode {episode_id}")
            features.append(
                tracker.step(
                    float(row["score_current"]),
                    None if row["score_next"] is None else float(row["score_next"]),
                    bool(row["is_final"]),
                    int(row["max_steps"]),
                )
            )
            actions.append(action_id)
            labels.append(label)
            weights.append(label_weight)
            start = max(0, len(features) - max_length)
            sample = (features[start:].copy(), actions[start:].copy(), labels[-1], weights[-1])
            (validation if _validation_episode(episode_id, validation_fraction) else train).append(sample)
    if not train or not validation:
        raise ValueError("episode split produced an empty train or validation set")
    return train, validation


class CompletionDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate(samples):
    lengths = torch.tensor([len(features) for features, _, _, _ in samples], dtype=torch.long)
    max_length = int(lengths.max())
    numeric = torch.zeros(len(samples), max_length, len(FEATURE_NAMES), dtype=torch.float32)
    actions = torch.full((len(samples), max_length), 10, dtype=torch.long)
    labels = torch.tensor([label for _, _, label, _ in samples], dtype=torch.float32)
    weights = torch.tensor([weight for _, _, _, weight in samples], dtype=torch.float32)
    for index, (features, action_ids, _, _) in enumerate(samples):
        length = len(features)
        numeric[index, :length] = torch.tensor(features, dtype=torch.float32)
        actions[index, :length] = torch.tensor(action_ids, dtype=torch.long)
    return numeric, actions, lengths, labels, weights


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = brier_sum = weight_sum = correct = 0.0
    true_positive = false_positive = false_negative = 0.0
    with torch.inference_mode():
        for numeric, actions, lengths, labels, weights in loader:
            numeric, actions, labels, weights = (
                numeric.to(device), actions.to(device), labels.to(device), weights.to(device)
            )
            logits, _ = model(numeric, actions, lengths=lengths)
            probabilities = torch.sigmoid(logits)
            predictions, hard_labels = probabilities >= 0.5, labels >= 0.5
            loss_sum += float((criterion(logits, labels) * weights).sum().item())
            brier_sum += float((((probabilities - labels) ** 2) * weights).sum().item())
            weight_sum += float(weights.sum().item())
            correct += float(((predictions == hard_labels).float() * weights).sum().item())
            true_positive += float((predictions & hard_labels).float().mul(weights).sum().item())
            false_positive += float((predictions & ~hard_labels).float().mul(weights).sum().item())
            false_negative += float((~predictions & hard_labels).float().mul(weights).sum().item())
    precision = true_positive / max(true_positive + false_positive, 1e-12)
    recall = true_positive / max(true_positive + false_negative, 1e-12)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    denominator = max(weight_sum, 1e-12)
    return {
        "loss": loss_sum / denominator,
        "accuracy": correct / denominator,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier_sum / denominator,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path)
    parser.add_argument("--model", choices=("temporal_gru", "dillm_mfd"), default="temporal_gru")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.metrics_output is None:
        args.metrics_output = args.output.with_suffix(".metrics.json")
    if args.epochs <= 0 or args.batch_size <= 0 or args.max_sequence_length <= 0:
        parser.error("epochs, batch-size, and max-sequence-length must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be in (0, 1)")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_samples, validation_samples = load_sequences(
        args.data, args.max_sequence_length, args.validation_fraction
    )
    train_loader = DataLoader(
        CompletionDataset(train_samples), batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    validation_loader = DataLoader(
        CompletionDataset(validation_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    device = torch.device(args.device)
    if args.model == "dillm_mfd":
        model = DillmStyleMFDClassifier(DillmMFDConfig()).to(device)
    else:
        model = SubgoalCompletionClassifier(CompletionClassifierConfig()).to(device)
    positive_count = sum(label * weight for _, _, label, weight in train_samples)
    negative_count = sum((1.0 - label) * weight for _, _, label, weight in train_samples)
    if positive_count <= 0:
        raise ValueError("training data contains no positive completion labels")
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative_count / positive_count, dtype=torch.float32, device=device),
        reduction="none",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_loss = float("inf")
    best_epoch = None
    metric_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = count = 0.0
        for numeric, actions, lengths, labels, weights in train_loader:
            numeric, actions, labels, weights = (
                numeric.to(device), actions.to(device), labels.to(device), weights.to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(numeric, actions, lengths=lengths)
            loss = (criterion(logits, labels) * weights).sum() / weights.sum().clamp_min(1e-12)
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * float(weights.sum().item())
            count += float(weights.sum().item())
        validation_metrics = evaluate(model, validation_loader, criterion, device)
        validation_loss = validation_metrics["loss"]
        train_loss = running_loss / count
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} "
            f"validation_loss={validation_loss:.6f} validation_accuracy={validation_metrics['accuracy']:.4f} "
            f"validation_f1={validation_metrics['f1']:.4f} validation_brier={validation_metrics['brier']:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            model.save_checkpoint(args.output)

        metric_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                **{f"validation_{name}": value for name, value in validation_metrics.items() if name != "loss"},
            }
        )
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(
            json.dumps(
                {
                    "data": str(args.data),
                    "checkpoint": str(args.output),
                    "train_samples": len(train_samples),
                    "validation_samples": len(validation_samples),
                    "configuration": {
                        "model": args.model,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                        "max_sequence_length": args.max_sequence_length,
                        "validation_fraction": args.validation_fraction,
                        "seed": args.seed,
                    },
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_loss,
                    "epochs": metric_history,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(f"saved best checkpoint to {args.output} (validation_loss={best_loss:.6f})")
    print(f"saved training metrics to {args.metrics_output}")


if __name__ == "__main__":
    main()
