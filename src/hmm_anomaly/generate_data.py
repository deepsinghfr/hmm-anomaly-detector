"""Generate reproducible normal and fault-injected simulated machine data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate_normal(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    # Three recurring operating regimes with smooth latent transitions.
    states = np.zeros(n_samples, dtype=int)
    transition = np.array([[0.965, 0.030, 0.005], [0.025, 0.950, 0.025], [0.010, 0.035, 0.955]])
    states[0] = 0
    for index in range(1, n_samples):
        states[index] = rng.choice(3, p=transition[states[index - 1]])
    means = np.array([[0.30,  sixty if False else 60.0, 5.0],
                      [0.48, 68.0, 4.6],
                      [0.38, 64.0, 5.4]])
    scales = np.array([[0.045, 1.8, 0.18], [0.055, 2.0, 0.20], [0.050, 1.6, 0.17]])
    values = rng.normal(means[states], scales[states])
    # Small autocorrelated component makes the sensor stream less iid.
    for i in range(1, n_samples):
        values[i, 0] += 0.35 * (values[i - 1, 0] - means[states[i - 1], 0])
    return values


def generate_dataset(output_dir: str = "data", seed: int = 42,
                     train_samples: int = 5000, test_samples: int = 2500) -> None:
    rng = np.random.default_rng(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    train_values = simulate_normal(train_samples, rng)
    train = pd.DataFrame(train_values, columns=["vibration", "temperature", "pressure"])
    train.insert(0, "timestamp", pd.date_range("2025-01-01", periods=train_samples, freq="s"))
    train.to_csv(output / "normal_train.csv", index=False)

    test_values = simulate_normal(test_samples, rng)
    labels = np.zeros(test_samples, dtype=int)
    # Fault intervals: elevated vibration/temperature and a pressure drop.
    intervals = [(650, 760), (1450, 1580), (2050, 2160)]
    for start, end in intervals:
        end = min(end, test_samples)
        if start >= test_samples:
            continue
        length = end - start
        ramp = np.linspace(0.6, 1.0, length)
        test_values[start:end, 0] += 0.45 * ramp + rng.normal(0, 0.04, length)
        test_values[start:end, 1] += 10.0 * ramp + rng.normal(0, 0.8, length)
        test_values[start:end, 2] -= 1.1 * ramp + rng.normal(0, 0.08, length)
        labels[start:end] = 1
    test = pd.DataFrame(test_values, columns=["vibration", "temperature", "pressure"])
    test.insert(0, "timestamp", pd.date_range("2025-01-02", periods=test_samples, freq="s"))
    test["is_anomaly"] = labels
    test.to_csv(output / "test_stream.csv", index=False)
    print(f"Generated {len(train)} normal training rows and {len(test)} test rows in {output}")


def main():
    parser = argparse.ArgumentParser(description="Generate simulated machine sensor data.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples", type=int, default=5000)
    parser.add_argument("--test-samples", type=int, default=2500)
    args = parser.parse_args()
    generate_dataset(args.output_dir, args.seed, args.train_samples, args.test_samples)


if __name__ == "__main__":
    main()
