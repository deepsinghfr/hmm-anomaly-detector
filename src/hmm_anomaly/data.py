"""CSV loading and feature validation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_sensor_csv(path: str, feature_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(path)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required sensor columns: {missing}")
    values = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError("Sensor features contain missing or non-numeric values; clean or impute them first.")
    array = values.to_numpy(dtype=float)
    if len(array) < 2:
        raise ValueError("At least two sensor observations are required.")
    if not np.isfinite(array).all():
        raise ValueError("Sensor features must contain only finite values.")
    return frame, array
