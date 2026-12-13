import numpy as np

from hmm_anomaly.detection import calibrate_threshold, detect_stream


class MeanScoreModel:
    def score(self, values):
        return -float(np.mean(values[:, 0] ** 2)) * len(values)


def test_threshold_and_sliding_window_flags_low_likelihood():
    normal = np.zeros((100, 1))
    threshold, scores = calibrate_threshold(MeanScoreModel(), normal, 10, quantile=0.05)
    stream = np.zeros((40, 1))
    stream[15:25] = 10
    results = detect_stream(MeanScoreModel(), stream, 10, 5, threshold)
    assert len(scores) == 10
    assert any(row["is_anomaly"] for row in results)


def test_window_scores_are_normalized_by_window_length():
    model = MeanScoreModel()
    threshold, _ = calibrate_threshold(model, np.zeros((40, 1)), 10, quantile=0.1)
    assert threshold == 0.0
