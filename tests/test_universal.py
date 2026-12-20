from io import BytesIO

import numpy as np
import pandas as pd
import pytest

import experiment as exp
from evaluation import comparison
from export import ROW, csv_bytes, excel_bytes, transactions
from models import DEFAULTS, FOREST, LOF, practical, predict
from preprocessing import DATE, FEATURE, ID, MONEY, TARGET, configure, suggest


def mixed():
    return pd.DataFrame(
        {
            "transaction_id": range(100),
            "сумма": np.arange(100, dtype=float),
            "channel": ["web", "shop"] * 40 + ["future"] * 20,
            "online": [True, False] * 50,
            "дата": pd.date_range("2025-01-01", periods=100, freq="12h").astype(str),
            "решение": ["bad", "ok", "ok", "ok", "ok"] * 20,
            "empty": np.nan,
            "fixed": 7,
        }
    )


def prepare(raw):
    roles = {c: suggest(raw[c]) for c in raw}
    roles["решение"] = TARGET
    return configure(raw, roles, mapping={"bad": 1, "ok": 0})


def test_mixed():
    raw = mixed()
    raw.loc[1, "сумма"] = np.nan
    raw.loc[2, "channel"] = None
    frame = prepare(raw)
    assert list(frame.attrs["features"].values()) == [
        MONEY,
        FEATURE,
        FEATURE,
        DATE,
        FEATURE,
        FEATURE,
    ]
    assert suggest(raw.transaction_id) == ID
    results = practical(frame, DEFAULTS, limit=4)
    assert "Accuracy" not in comparison(results)
    for result in results.values():
        assert result.prediction.sum() == 4
        assert result.detector.scaler.dropped == ["empty", "fixed"]
        assert np.isfinite(result.score).all()
        table = transactions(result)
        pd.testing.assert_frame_equal(table[raw.columns], raw)
        assert table[ROW].tolist() == list(range(2, 102))
        assert set(table.Результат) <= {"TP", "TN", "FP", "FN"}
        assert pd.read_csv(BytesIO(csv_bytes(table)), sep=";").решение.equals(raw.решение)
    book = excel_bytes(results, LOF, "mixed.csv")
    assert pd.read_excel(BytesIO(book)).transaction_id.equals(raw.transaction_id)
    parts, scores = exp.run(frame, [FOREST])
    assert parts.Строк.tolist() == [60, 20, 20]
    result = scores[FOREST][exp.TEST]
    scaler = result.detector.scaler
    assert "future" not in scaler.encoders["channel"].categories_[0]
    assert scaler.medians["сумма"] == raw.сумма[:60].median()
    assert result.rows.index.tolist() == list(range(80, 100))
    assert len(exp.evaluate(scores, [5])) == 7


def test_reuse():
    raw = mixed().drop(columns="решение")
    model = practical(raw[:80], DEFAULTS)[LOF].detector
    assert model.estimator.novelty
    assert np.isfinite(predict(model, raw[80:]).score).all()
    with pytest.raises(ValueError):
        predict(model, raw[80:].drop(columns="channel"))
    with pytest.raises(ValueError):
        predict(model, raw[80:].assign(channel=3))
    with pytest.raises(ValueError):
        predict(model, configure(raw[80:], cycles=False))


def test_numeric():
    raw = pd.DataFrame({"x": range(100), "y": np.arange(100) ** 2})
    assert len(practical(raw, DEFAULTS)[FOREST].rows) == 100
    with pytest.raises(ValueError):
        exp.run(raw)
    _, scores = exp.run(raw.assign(label=[0, 1] * 50), [FOREST])
    assert len(scores[FOREST][exp.TEST].rows) == 20
    with pytest.raises(ValueError):
        practical(raw.assign(x=1, y=np.nan), DEFAULTS)


def test_clock_and_category_limit():
    raw = pd.DataFrame({"time": ["23:59", "00:01", "12:00"]})
    scaler = practical(raw, DEFAULTS)[FOREST].detector.scaler
    assert len(scaler.feature_names_out) == 2
    raw = pd.DataFrame({"city": [f"city{i}" for i in range(100)]})
    assert practical(raw, DEFAULTS)[FOREST].detector.estimator.n_features_in_ == 32


def test_original_text():
    from data_loader import load_table

    raw = load_table("test.csv", b"id,region,amount\n0001,NA,1\n0002,GB,2")
    assert raw.id.tolist() == ["0001", "0002"]
    assert raw.region.iloc[0] == "NA"
    buf = BytesIO()
    raw.to_excel(buf, index=False)
    assert load_table("test.xlsx", buf.getvalue()).id.tolist() == ["0001", "0002"]


def test_uploaded_panel(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    app.radio(key="source").set_value("Загрузить файл").run()
    raw = mixed().rename(columns={"решение": "label"})
    app.file_uploader[0].set_value(
        ("mixed.csv", raw.to_csv(index=False).encode(), "text/csv")
    ).run()
    next(widget for widget in app.radio if widget.label == "Режим").set_value("Практический").run()
    next(widget for widget in app.radio if widget.label == "Стратегия").set_value("Top-K").run()
    next(widget for widget in app.button if widget.label == "Запустить анализ").click().run()
    assert not app.exception and not app.error
    assert "Accuracy" not in app.session_state["summary"]
    app.radio(key="page").set_value("Обнаружение аномалий").run()
    assert not app.exception and not app.error
    app.radio(key="page").set_value("Исследовательский эксперимент").run()
    next(widget for widget in app.button if widget.label == "Запустить эксперимент").click().run()
    assert not app.exception and not app.error
    assert app.session_state["study"][0].Строк.sum() == 100
