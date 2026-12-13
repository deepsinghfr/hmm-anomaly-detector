"""Training-calibrated sliding-window anomaly detection."""
from __future__ import annotations

import numpy as np


def window_scores(model, values: np.ndarray, window_size: int, stride: int) -> list[dict]:
    if window_size < 2 or stride < 1:
        raise ValueError("window_size must be >= 2 and stride must be >= 1.")
    if len(values) < window_size:
        raise ValueError("The sequence must be at least one full window long.")
    rows = []
    for start in range(0, len(values) - window_size + 1, stride):
        end = start + window_size
        score = float(model.score(values[start:end]) / window_size)
        rows.append({"start": start, "end": end, "average_log_likelihood": score})
    return rows


def calibrate_threshold(model, normal_values: np.ndarray, window_size: int,
                        quantile: float = 0.01) -> tuple[float, np.ndarray]:
    if not 0.0 < quantile < 0.5:
        raise ValueError("quantile must be between 0 and 0.5.")
    # Non-overlapping windows reduce dependence between calibration scores.
    scores = window_scores(model, normal_values, window_size, window_size)
    score_array = np.asarray([row["average_log_likelihood"] for row in scores])
    return float(np.quantile(score_array, quantile)), score_array


def detect_stream(model, values: np.ndarray, window_size: int, stride: int,
                  threshold: float) -> list[dict]:
    rows = window_scores(model, values, window_size, stride)
    for row in rows:
        row["is_anomaly"] = bool(row["average_log_likelihood"] < threshold)
    return rows
