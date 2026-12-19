from io import BytesIO
from pathlib import Path
from time import perf_counter

import pandas as pd
import pytest

from data_loader import load_table
from evaluation import comparison
from models import DEFAULTS, analyze, predict

SOURCE = Path("data/creditcard.csv")


@pytest.mark.skipif(not SOURCE.exists(), reason="Нет локального набора Kaggle")
def test_real():
    start = perf_counter()
    frame = load_table(SOURCE.name, SOURCE.read_bytes())
    print("CSV", perf_counter() - start, frame.shape, frame.Class.sum(), frame.duplicated().sum())
    assert frame.shape == (284807, 31) and frame.Class.sum() == 492
    results = analyze(frame, DEFAULTS)
    print(comparison(results).to_string(index=False), "total", perf_counter() - start)
    first, second = results.values()
    assert first.rows.index.equals(second.rows.index)
    assert len(first.rows) == 56746
    buf = BytesIO()
    sample = first.rows.head(100).drop(columns="Class")
    sample.to_excel(buf, index=False, engine="openpyxl")
    other = load_table("test.xlsx", buf.getvalue())
    pd.testing.assert_frame_equal(sample.reset_index(drop=True), other, check_dtype=False)
    for result in results.values():
        assert (predict(result.detector, other).prediction == result.prediction[:100]).all()
