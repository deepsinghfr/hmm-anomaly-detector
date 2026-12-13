"""Plot raw sensor readings and shaded detected anomaly windows."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_detection(frame: pd.DataFrame, results: list[dict], feature_columns: list[str],
                   output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    x = frame["timestamp"] if "timestamp" in frame.columns else range(len(frame))
    fig, axes = plt.subplots(len(feature_columns), 1, figsize=(14, 3.2 * len(feature_columns)), sharex=True)
    if len(feature_columns) == 1:
        axes = [axes]
    for axis, feature in zip(axes, feature_columns):
        axis.plot(x, frame[feature], linewidth=0.8, label=feature)
        for row in results:
            if row["is_anomaly"]:
                left, right = row["start"], min(row["end"], len(frame) - 1)
                axis.axvspan(x.iloc[left] if hasattr(x, "iloc") else left,
                             x.iloc[right] if hasattr(x, "iloc") else right,
                             alpha=0.22, color="red")
        axis.set_ylabel(feature)
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time")
    fig.suptitle("Gaussian HMM — detected anomalous windows (shaded)")
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
