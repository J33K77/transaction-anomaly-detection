from io import BytesIO

import pandas as pd
from openpyxl import load_workbook

from export import FLAG, ROW, SCORE, csv_bytes, excel_bytes, select, transactions
from models import DEFAULTS, FOREST, analyze, predict


def test_reports(frame):
    results = analyze(frame, DEFAULTS)
    result = results[FOREST]
    result.prediction[:3] = [1, 0, 1]
    table = transactions(result)
    for flag in [None, 0, 1]:
        subset = select(table, flag)
        raw = csv_bytes(subset)
        assert raw.startswith(b"\xef\xbb\xbf")
        copy = pd.read_csv(BytesIO(raw), sep=";")
        pd.testing.assert_frame_equal(copy, subset.reset_index(drop=True))
        if flag is not None:
            assert copy[FLAG].eq(flag).all()
        assert copy[SCORE].is_monotonic_decreasing
    assert table[ROW].tolist() == (result.rows.index + 2).tolist()
    book = load_workbook(BytesIO(excel_bytes(results, FOREST, "=cmd", filtered=subset)))
    assert book.sheetnames == [
        "Все транзакции",
        "Аномальные транзакции",
        "Нормальные транзакции",
        "Отбор",
        "Метрики качества",
        "Сравнение моделей",
        "Параметры анализа",
    ]
    all_rows, anomalies, normal, selection, metrics, compare, params = book.worksheets
    assert all_rows.max_row == len(table) + 1 == normal.max_row + anomalies.max_row - 1
    assert selection.max_row == anomalies.max_row
    assert all_rows["C2"].data_type == "n" and all_rows["A1"].font.bold
    assert all_rows.freeze_panes == "A2" and all_rows.auto_filter.ref
    assert len(all_rows.conditional_formatting)
    assert params["A2"].value == "'=cmd"
    assert compare.max_row == metrics.max_row == 3
    assert [r[2] for r in list(anomalies.values)[1:]] == sorted(
        [r[2] for r in list(anomalies.values)[1:]], reverse=True
    )
    new = predict(result.detector, result.rows.drop(columns="Class"))
    raw = excel_bytes({FOREST: new}, FOREST, "test.csv")
    assert "Метрики качества" not in load_workbook(BytesIO(raw)).sheetnames
    assert b"'=1" in csv_bytes(pd.DataFrame({"x": ["=1"]}))
