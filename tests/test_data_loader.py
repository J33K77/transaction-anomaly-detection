from io import BytesIO
from zipfile import BadZipFile

import pandas as pd
import pytest

from data_loader import load_table, sheets


def test_formats():
    data = pd.DataFrame({"Сумма": [1, 2], "Time": [0, 3]})
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for title, table in [
            ("Пустой", data.head(0)),
            ("Данные", data),
            ("Формула", pd.DataFrame({"Time": ["=1+2"]})),
        ]:
            table.to_excel(writer, sheet_name=title, index=False)
    raw = buf.getvalue()
    assert sheets(raw) == ["Пустой", "Данные", "Формула"]
    for sep, enc in [(",", "utf8"), (";", "cp1251")]:
        content = data.to_csv(index=False, sep=sep).encode(enc)
        pd.testing.assert_frame_equal(
            load_table("a.csv", content), load_table("b.xlsx", raw, "Данные")
        )
    for title in ["Пустой", "Формула"]:
        with pytest.raises(ValueError):
            load_table("b.xlsx", raw, title)


@pytest.mark.parametrize(
    "name,data",
    [
        ("a.csv", b""),
        ("a.xls", b"x"),
        ("a.xlsx", b"xx"),
        ("a.csv", b"a,a\n1,2"),
        ("a.csv", b"a,b\n1,2,3"),
        ("a.csv", b"a,\n1,2"),
        ("a.csv", b"a,b\n"),
    ],
)
def test_bad_files(name, data):
    with pytest.raises((ValueError, BadZipFile)):
        load_table(name, data)
