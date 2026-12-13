import numpy as np
import pandas as pd
import pytest

from hmm_anomaly.data import load_sensor_csv


def test_load_sensor_csv(tmp_path):
    path = tmp_path / "sensor.csv"
    pd.DataFrame({"vibration": [0.1, 0.2], "temperature": [60, 61]}).to_csv(path, index=False)
    frame, values = load_sensor_csv(str(path), ["vibration", "temperature"])
    assert len(frame) == 2
    assert values.shape == (2, 2)


def test_load_sensor_csv_rejects_missing_values(tmp_path):
    path = tmp_path / "sensor.csv"
    pd.DataFrame({"vibration": [0.1, np.nan]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_sensor_csv(str(path), ["vibration"])
