import numpy as np
import pandas as pd
import pytest

from preprocessing import FEATURES, fit_scaler, split, validate


def test_split(frame):
    train, test = split(pd.concat([frame, frame.iloc[:3]], ignore_index=True))
    assert (len(train), len(test)) == (80, 20)
    assert test.index.equals(split(frame)[1].index)
    assert not set(train.index) & set(test.index)
    assert test.Class.sum() == 2
    pd.testing.assert_frame_equal(test, frame.loc[test.index])
    scaler = fit_scaler(train)
    assert list(scaler.feature_names_in_) == FEATURES
    np.testing.assert_allclose(scaler.mean_, train[FEATURES].mean())
    assert not np.allclose(scaler.mean_, frame[FEATURES].mean())
    np.testing.assert_allclose(scaler.transform(train[FEATURES]).std(axis=0), 1)
    with pytest.raises(ValueError, match="противоречивые"):
        split(pd.concat([frame, frame.head(1).assign(Class=0)]))


@pytest.mark.parametrize("value", [np.nan, np.inf, "abc", -1])
def test_bad_value(frame, value):
    with pytest.raises(ValueError, match="Amount"):
        validate(frame.assign(Amount=value))
    with pytest.raises(ValueError, match="V3"):
        validate(frame.drop(columns="V3"))
    with pytest.raises(ValueError, match="Class"):
        validate(frame.assign(Class=2))
