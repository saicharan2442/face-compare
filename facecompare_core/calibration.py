from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)

CalibrationCriterion = Literal["eer", "max_far"]


def _validated_inputs(
    labels: list[int] | np.ndarray,
    distances: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(labels, dtype=np.int8)
    values = np.asarray(distances, dtype=np.float64)
    if y_true.ndim != 1 or values.ndim != 1 or y_true.shape != values.shape:
        raise ValueError("Labels and distances must be one-dimensional arrays of equal size")
    if len(y_true) == 0 or not np.all(np.isin(y_true, (0, 1))):
        raise ValueError("Provide a non-empty dataset labeled with 0 (impostor) or 1 (genuine)")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 2.0):
        raise ValueError("Cosine distances must be finite values between 0 and 2")
    if len(np.unique(y_true)) != 2:
        raise ValueError("Calibration requires both genuine and impostor pairs")
    return y_true, values


def calibrate_threshold(
    labels: list[int] | np.ndarray,
    distances: list[float] | np.ndarray,
    *,
    criterion: CalibrationCriterion,
    max_far: float | None = None,
) -> dict[str, Any]:
    y_true, values = _validated_inputs(labels, distances)
    if criterion == "max_far":
        if max_far is None or not 0.0 <= max_far <= 1.0:
            raise ValueError("max_far calibration requires a value between 0 and 1")
    elif criterion != "eer":
        raise ValueError(f"Unsupported calibration criterion: {criterion}")

    false_positive_rate, true_positive_rate, score_thresholds = roc_curve(
        y_true,
        -values,
        pos_label=1,
        drop_intermediate=False,
    )
    false_negative_rate = 1.0 - true_positive_rate
    eer_index = int(np.argmin(np.abs(false_positive_rate - false_negative_rate)))

    if criterion == "eer":
        selected_index = eer_index
    else:
        eligible = np.flatnonzero(false_positive_rate <= float(max_far))
        if eligible.size == 0:
            raise ValueError("No threshold satisfies the requested FAR constraint")
        selected_index = max(
            (int(index) for index in eligible),
            key=lambda index: (true_positive_rate[index], score_thresholds[index]),
        )

    score_threshold = float(score_thresholds[selected_index])
    if np.isposinf(score_threshold):
        distance_threshold = -1e-12
    elif np.isneginf(score_threshold):
        distance_threshold = 2.0
    else:
        distance_threshold = float(np.clip(-score_threshold, 0.0, 2.0))

    return {
        "criterion": criterion,
        "threshold": distance_threshold,
        "target_far": max_far,
        "auc": float(auc(false_positive_rate, true_positive_rate)),
        "eer": float((false_positive_rate[eer_index] + false_negative_rate[eer_index]) / 2.0),
        "calibration_far": float(false_positive_rate[selected_index]),
        "calibration_frr": float(false_negative_rate[selected_index]),
        "calibration_tpr": float(true_positive_rate[selected_index]),
        "calibration_fpr": float(false_positive_rate[selected_index]),
        "roc": {
            "false_positive_rate": false_positive_rate.tolist(),
            "true_positive_rate": true_positive_rate.tolist(),
            "distance_threshold": [
                -1e-12 if np.isposinf(value) else float(np.clip(-value, 0.0, 2.0))
                for value in score_thresholds
            ],
        },
    }


def evaluate_threshold(
    labels: list[int] | np.ndarray,
    distances: list[float] | np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    y_true, values = _validated_inputs(labels, distances)
    if not np.isfinite(threshold):
        raise ValueError("Evaluation threshold must be finite")

    predictions = (values <= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=[1],
        average=None,
        zero_division=0,
    )
    impostor_count = int(np.sum(y_true == 0))
    genuine_count = int(np.sum(y_true == 1))
    return {
        "far": float(fp / impostor_count),
        "frr": float(fn / genuine_count),
        "tpr": float(tp / genuine_count),
        "fpr": float(fp / impostor_count),
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "f1": float(f1[0]),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }
