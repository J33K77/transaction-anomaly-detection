import numpy as np
import pytest

from models import DEFAULTS, LOF, analyze, predict
from preprocessing import FEATURES, split


def test_analysis(frame):
    train, test = split(frame)
    for name, result in analyze(frame, DEFAULTS).items():
        model = result.detector
        if name == LOF:
            assert model.estimator.novelty
        assert result.rows.index.equals(test.index)
        x = model.scaler.transform(test[FEATURES])
        np.testing.assert_array_equal(result.prediction, model.estimator.predict(x) == -1)
        np.testing.assert_allclose(result.score, -model.estimator.score_samples(x))
        other = predict(model, test.drop(columns="Class"))
        np.testing.assert_allclose(result.score, other.score)
        with pytest.raises(ValueError, match="совпадение"):
            predict(model, train)
        with pytest.raises(ValueError, match="V1"):
            predict(model, test.drop(columns="V1"))
