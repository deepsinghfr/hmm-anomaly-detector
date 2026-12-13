"""Gaussian HMM fitting and BIC-based hidden-state selection."""
from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM


def diagonal_gaussian_parameter_count(n_states: int, n_features: int) -> int:
    """Count free start, transition, mean, and diagonal covariance parameters."""
    k, d = n_states, n_features
    return (k - 1) + k * (k - 1) + 2 * k * d


def select_hmm(
    X: np.ndarray,
    state_counts: range | tuple[int, ...] = range(2, 6),
    random_state: int = 42,
    n_iter: int = 200,
    n_restarts: int = 3,
) -> tuple[GaussianHMM, list[dict]]:
    """Select the Gaussian HMM with minimum BIC over candidate state counts."""
    if X.ndim != 2 or len(X) < 10:
        raise ValueError("X must be a 2D array with at least 10 observations.")
    n_samples, n_features = X.shape
    results = []
    best_model, best_bic = None, float("inf")

    for states in state_counts:
        if states < 2:
            raise ValueError("Candidate hidden-state counts must be at least 2.")
        best_candidate, best_log_likelihood = None, -np.inf
        for restart in range(n_restarts):
            model = GaussianHMM(
                n_components=states,
                covariance_type="diag",
                n_iter=n_iter,
                random_state=random_state + restart,
                min_covar=1e-3,
                implementation="log",
            )
            try:
                model.fit(X)
                likelihood = float(model.score(X))
                if np.isfinite(likelihood) and likelihood > best_log_likelihood:
                    best_candidate, best_log_likelihood = model, likelihood
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
        if best_candidate is None:
            continue
        parameters = diagonal_gaussian_parameter_count(states, n_features)
        bic = -2.0 * best_log_likelihood + parameters * np.log(n_samples)
        results.append({
            "n_states": int(states),
            "log_likelihood": float(best_log_likelihood),
            "n_parameters": int(parameters),
            "bic": float(bic),
        })
        if bic < best_bic:
            best_model, best_bic = best_candidate, bic

    if best_model is None:
        raise RuntimeError("All HMM candidates failed to fit. Check the input data.")
    return best_model, results
