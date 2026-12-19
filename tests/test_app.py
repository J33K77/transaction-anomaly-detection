from io import BytesIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def find(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def check(app):
    app.run()
    assert not app.exception
    assert not app.error


def test_workflow(frame, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    app.radio(key="source").set_value("Загрузить файл").run()
    app.file_uploader[0].set_value(("bad.csv", b"a,b\n1,2", "text/csv")).run()
    assert app.error and not app.exception
    app.file_uploader[0].set_value(("test.csv", frame.to_csv(index=False).encode(), "text/csv"))
    check(app)
    find(app.slider, "Число деревьев").set_value(30)
    find(app.button, "Запустить анализ").click()
    check(app)
    assert app.success and len(app.session_state["results"]) == 2
    for page in ["Анализ данных", "О системе", "Сравнение моделей", "Обнаружение аномалий"]:
        app.radio(key="page").set_value(page)
        check(app)
        assert len(app.session_state["results"]) == 2
    find(app.selectbox, "Показать").select("Все")
    check(app)
    for fmt in ["CSV", "Excel"]:
        find(app.radio, "Формат").set_value(fmt)
        check(app)
        find(app.button, "Подготовить файл").click()
        check(app)
        assert app.get("download_button")
    find(app.slider, "Число деревьев").set_value(40)
    check(app)
    assert "results" not in app.session_state
    find(app.selectbox, "Алгоритм").select("Isolation Forest")
    check(app)
    find(app.button, "Запустить анализ").click()
    check(app)
    assert len(app.session_state["results"]) == 1
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for i in [1, 2]:
            frame.drop(columns="Class").assign(Time=10 + i).to_excel(
                writer, sheet_name=str(i), index=False
            )
    app.file_uploader[0].set_value(("new.xlsx", buf.getvalue(), "application/octet-stream"))
    check(app)
    assert "results" not in app.session_state
    find(app.button, "Запустить анализ").click()
    check(app)
    assert app.success and "Accuracy" not in app.session_state["summary"]
    find(app.selectbox, "Лист книги").select("2")
    check(app)
    assert "results" not in app.session_state
    assert app.session_state["frame"].Time.eq(12).all()
    find(app.button, "Сбросить анализ").click()
    check(app)
    assert "trained" not in app.session_state
