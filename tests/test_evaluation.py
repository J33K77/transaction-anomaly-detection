from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluation import quality


def test_metrics():
    result = SimpleNamespace(
        rows=pd.DataFrame({"Class": [0, 0, 1, 1]}),
        prediction=np.array([0, 1, 0, 1]),
        score=np.array([0.1, 0.6, 0.4, 0.9]),
    )
    assert quality(result) == pytest.approx(
        {
            "Accuracy": 0.5,
            "Precision": 0.5,
            "Recall": 0.5,
            "F1-score": 0.5,
            "ROC-AUC": 0.75,
            "Average Precision": 5 / 6,
            "TP": 1,
            "TN": 1,
            "FP": 1,
            "FN": 1,
        }
    )
    result.prediction[:] = 0
    assert quality(result)["Precision"] == 0
    result.rows["Class"] = 0
    assert "ROC-AUC" not in quality(result)
    assert "Average Precision" not in quality(result)
    assert quality(result)["TN"] == 4
    del result.rows["Class"]
    assert quality(result) == {}
