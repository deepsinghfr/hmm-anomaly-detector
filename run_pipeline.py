"""Command-line entry point for HMM sensor anomaly detection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from hmm_anomaly.data import load_sensor_csv
from hmm_anomaly.detection import calibrate_threshold, detect_stream
from hmm_anomaly.model import select_hmm
from hmm_anomaly.visualize import plot_detection


def run(args):
    features = [name.strip() for name in args.features.split(",") if name.strip()]
    train_frame, train_raw = load_sensor_csv(args.train, features)
    test_frame, test_raw = load_sensor_csv(args.test, features)

    scaler = StandardScaler()
    train_values = scaler.fit_transform(train_raw)
    test_values = scaler.transform(test_raw)

    model, selection = select_hmm(
        train_values,
        state_counts=tuple(range(args.min_states, args.max_states + 1)),
        random_state=args.seed,
        n_iter=args.n_iter,
        n_restarts=args.restarts,
    )
    threshold, calibration_scores = calibrate_threshold(
        model, train_values, args.window_size, args.quantile
    )
    results = detect_stream(model, test_values, args.window_size, args.stride, threshold)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results_frame = pd.DataFrame(results)
    results_frame["start_time"] = [
        str(test_frame.iloc[row["start"]]["timestamp"]) if "timestamp" in test_frame.columns else row["start"]
        for row in results
    ]
    results_frame["end_time"] = [
        str(test_frame.iloc[min(row["end"] - 1, len(test_frame) - 1)]["timestamp"]) if "timestamp" in test_frame.columns else row["end"] - 1
        for row in results
    ]
    results_frame.to_csv(output / "detection_results.csv", index=False)

    selection_payload = {
        "selected_n_states": int(model.n_components),
        "selection_criterion": "minimum BIC",
        "candidates": selection,
        "threshold_quantile": args.quantile,
        "threshold_average_log_likelihood": threshold,
        "calibration_windows": int(len(calibration_scores)),
        "window_size": args.window_size,
        "stride": args.stride,
        "features": features,
    }
    (output / "model_selection.json").write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "scaler": scaler, "features": features,
                 "window_size": args.window_size, "stride": args.stride,
                 "threshold": threshold}, output / "hmm_model.joblib")

    metrics = {"number_of_test_windows": len(results),
               "flagged_windows": int(results_frame["is_anomaly"].sum())}
    if "is_anomaly" in test_frame.columns:
        truth = test_frame["is_anomaly"].astype(int).to_numpy()
        window_truth = np.array([int(truth[row["start"]:row["end"]].max()) for row in results])
        predicted = results_frame["is_anomaly"].astype(int).to_numpy()
        metrics.update({
            "precision": float(precision_score(window_truth, predicted, zero_division=0)),
            "recall": float(recall_score(window_truth, predicted, zero_division=0)),
            "f1": float(f1_score(window_truth, predicted, zero_division=0)),
            "confusion_matrix": confusion_matrix(window_truth, predicted).tolist(),
            "evaluation_unit": "window; positive if any ground-truth anomaly occurs in the window",
        })
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_detection(test_frame, results, features, str(output / "anomaly_detection.png"))
    print(json.dumps({"model_selection": selection_payload, "metrics": metrics}, indent=2))
    print(f"Saved artifacts to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Detect sensor anomalies using a Gaussian HMM.")
    parser.add_argument("--train", required=True, help="CSV containing normal-only training observations.")
    parser.add_argument("--test", required=True, help="CSV containing the continuous test stream.")
    parser.add_argument("--features", default="vibration,temperature,pressure")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--quantile", type=float, default=0.01)
    parser.add_argument("--min-states", type=int, default=2)
    parser.add_argument("--max-states", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=200)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_states < args.min_states:
        parser.error("--max-states must be >= --min-states")
    run(args)


if __name__ == "__main__":
    main()
