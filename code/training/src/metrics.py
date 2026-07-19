from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def classification_summary(truth, predictions) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predictions, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
    }


def topk_correct(logits, labels, k: int) -> int:
    k = min(k, logits.shape[1])
    top = np.argpartition(logits, -k, axis=1)[:, -k:]
    return int(sum(label in choices for label, choices in zip(labels, top)))

