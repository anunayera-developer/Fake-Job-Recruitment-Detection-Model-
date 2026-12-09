from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_curve,
    roc_auc_score,
)


def classification_metrics(model, features, labels) -> dict[str, float | int | list[list[int]]]:
    started = time.perf_counter()
    predictions = model.predict(features)
    elapsed = time.perf_counter() - started
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)[:, 1]
    else:
        scores = model.decision_function(features)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    false_positive_points, true_positive_points, _ = roc_curve(labels, scores)
    precision_points, recall_points, _ = precision_recall_curve(labels, scores)

    def compact_points(x_values, y_values, limit: int = 500) -> list[list[float]]:
        indices = np.linspace(0, len(x_values) - 1, min(limit, len(x_values)), dtype=int)
        return [[float(x_values[index]), float(y_values[index])] for index in indices]

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "false_positive_rate": float(false_positive / max(1, false_positive + true_negative)),
        "false_negative_rate": float(false_negative / max(1, false_negative + true_positive)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "roc_curve": compact_points(false_positive_points, true_positive_points),
        "precision_recall_curve": compact_points(recall_points, precision_points),
        "prediction_seconds": float(elapsed),
        "prediction_seconds_per_record": float(elapsed / max(1, len(labels))),
    }
