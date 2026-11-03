"""Teacher-forced action diagnostics; these do not replace closed-loop evaluation."""

import numpy as np


def action_predictions(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def action_metrics(prediction):
    predicted = np.asarray(prediction.predictions).reshape(-1)
    labels = np.asarray(prediction.label_ids).reshape(-1)
    if predicted.shape != labels.shape or not labels.size:
        raise ValueError("Action prediction/label shapes differ or are empty")
    metrics = {"accuracy": float((predicted == labels).mean())}
    recalls = []
    for action in range(8):
        subset = labels == action
        metrics[f"support_{action}"] = int(subset.sum())
        metrics[f"recall_{action}"] = float((predicted[subset] == action).mean()) if subset.any() else 0.0
        if subset.any():
            recalls.append(metrics[f"recall_{action}"])
    metrics["balanced_accuracy"] = float(np.mean(recalls)) if recalls else 0.0
    metrics["forward_only_accuracy"] = float((labels == 1).mean())
    return metrics
