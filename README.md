# Real-Time Sensor Anomaly Detection with Gaussian HMMs

An end-to-end anomaly-detection project using **Gaussian Hidden Markov Models (HMMs)** and `hmmlearn`. The model learns normal machine behavior from sensor time series, then scores sliding windows from a continuous stream. Windows with unusually low average log-likelihood are flagged as anomalies.

## What this project demonstrates

- Gaussian-emission HMM training using `hmmlearn`.
- Hidden-state selection using the Bayesian Information Criterion (BIC).
- A likelihood threshold calibrated only from normal training windows.
- Sliding-window scoring of a continuous test stream.
- Anomaly-region visualization over raw sensor readings.
- Optional evaluation against labelled synthetic anomalies.
- Reproducible synthetic sensor data generation and CSV input support.

## Repository layout

```text
hmm-anomaly-detector/
├── data/                    # Generated CSV files (not committed)
├── outputs/                 # Model, scores, metrics, plots (not committed)
├── src/hmm_anomaly/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── detection.py
│   ├── visualize.py
│   └── generate_data.py
├── tests/
│   ├── test_detection.py
│   └── test_data.py
├── run_pipeline.py
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## 1. Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/deepsinghfr/hmm-anomaly-detector.git
cd hmm-anomaly-detector

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

## 2. Generate reproducible sensor data

The included generator creates multivariate sensor readings for a simulated healthy machine and a separate continuous test stream containing injected faults.

```bash
python -m hmm_anomaly.generate_data --output-dir data --seed 42
```

It creates:
- `data/normal_train.csv` — normal-only training sequence.
- `data/test_stream.csv` — test sequence with normal and injected anomalous intervals.

Columns include `timestamp`, `vibration`, `temperature`, `pressure`, and (for evaluation only) `is_anomaly`. The training file contains only normal observations.

## 3. Run the complete pipeline

```bash
python run_pipeline.py \
  --train data/normal_train.csv \
  --test data/test_stream.csv \
  --output-dir outputs \
  --window-size 50 \
  --stride 5
```

The pipeline:
1. Fits a feature scaler on normal training data only.
2. Fits candidate Gaussian HMMs with different state counts.
3. Selects the state count with the lowest BIC.
4. Scores non-overlapping windows from the normal training sequence.
5. Sets the anomaly threshold to the configured lower quantile of normal-window average log-likelihood.
6. Scores overlapping sliding windows in the test stream.
7. Flags windows whose average log-likelihood is below the threshold.
8. Saves the model, scaler, threshold, window scores, metrics, and plot.

The average log-likelihood is used (window log-likelihood divided by the number of observations) so scores are comparable for a fixed window length.

## 4. Model selection and threshold rationale

### Number of hidden states

The number of hidden states is not assumed in advance. The training script evaluates a configurable range (default: 2–5) using multiple deterministic initializations. For each candidate it retains the best training likelihood and computes:

```
BIC = -2 × log_likelihood + p × log(n)
```

Here, `p` is the number of free parameters under diagonal Gaussian emissions, `n` is the number of training observations, and the selected model is the candidate with the lowest BIC. This balances fit against model complexity. The selected state count and BIC table are written to `outputs/model_selection.json`.

The hidden states represent recurring latent operating regimes inferred from the multivariate sensor sequence; they are not manually assigned machine labels.

### Anomaly threshold

The threshold is calibrated using only normal training data. The training sequence is divided into non-overlapping windows and the lower-tail quantile (default 1st percentile) of their average log-likelihoods is used. A test window is flagged when its average log-likelihood is **below** this threshold.

This is an unsupervised operating point, not a universal failure boundary. In a real deployment, choose the quantile using validation data, acceptable false-alarm rate, and maintenance costs. Do not tune it against the final test labels.

## 5. Outputs

After running the pipeline:

- `outputs/hmm_model.joblib` — fitted scaler and HMM.
- `outputs/model_selection.json` — BIC and likelihood by state count.
- `outputs/detection_results.csv` — window start/end, score, and anomaly flag.
- `outputs/metrics.json` — precision, recall, F1, and confusion matrix when test labels are available.
- `outputs/anomaly_detection.png` — sensor time series with detected regions shaded.

## 6. Use your own sensor CSV

Provide a normal-only training CSV and a test-stream CSV. Both must contain the same numeric feature columns. The default features are `vibration`, `temperature`, and `pressure`; override them with `--features`.

Example:

```bash
python run_pipeline.py \
  --train path/to/normal.csv \
  --test path/to/stream.csv \
  --features vibration,temperature,pressure
```

The test CSV may optionally contain an `is_anomaly` column (0 = normal, 1 = anomaly) for evaluation. This label is never used to fit the HMM or calibrate the threshold.

## 7. Run tests

```bash
pytest
```

## Limitations and production considerations

- HMM likelihood depends on feature scaling and window length; use the same fitted scaler and window length at inference.
- Overlapping windows produce correlated scores.
- A low likelihood means the sequence is unusual under the learned normal model; it does not identify the physical cause.
- Synthetic anomalies are illustrative, not a substitute for validation on real machine faults.
- Monitor false alarms, missed detections, sensor drift, missing values, and model retraining needs before operational use.

## Tech stack

Python, NumPy, pandas, scikit-learn, hmmlearn, Matplotlib, joblib, pytest.
