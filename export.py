"""Экспорт выбранного прогноза и общей сводки измерений."""

from io import BytesIO

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from evaluation import comparison
from models import Result

FLAG = "Прогноз"
SCORE = "Оценка аномальности"
ROW = "Строка файла"
ALGO = "Алгоритм"


def transactions(result: Result) -> pd.DataFrame:
    table = result.rows.copy(deep=False)
    for name, value in {
        ALGO: result.detector.name,
        SCORE: result.score,
        FLAG: result.prediction,
        ROW: result.rows.index + 2,
    }.items():
        table.insert(0, name, value)
    return table


def select(
    table: pd.DataFrame, flag: int | None = None, order: str = SCORE, ascending: bool = False
) -> pd.DataFrame:
    if flag is not None:
        table = table[table[FLAG] == flag]
    return table.sort_values(order, ascending=ascending, kind="stable")


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_bytes(table: pd.DataFrame) -> bytes:
    clean = table.copy(deep=False)
    for col in clean.select_dtypes(include=["object", "string"]):
        clean[col] = clean[col].map(safe)
    return clean.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")


def add_sheet(book: Workbook, name: str, table: pd.DataFrame) -> None:
    sheet = book.create_sheet(name)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(table.columns))}{len(table) + 1}"
    headers = []
    for i, col in enumerate(table, 1):
        width = max([len(col), *table[col].head(100).astype(str).str.len()])
        dimension = sheet.column_dimensions[get_column_letter(i)]
        dimension.width = min(60, max(14, width + 4))
        if col == "Amount":
            dimension.number_format = "#,##0.00"
        elif table[col].dtype.kind == "f":
            dimension.number_format = "0.000000"
        cell = WriteOnlyCell(sheet, value=col)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="145D62")
        headers.append(cell)
    sheet.append(headers)
    if FLAG in table and len(table):
        end = get_column_letter(len(table.columns))
        flag = get_column_letter(table.columns.get_loc(FLAG) + 1)
        sheet.conditional_formatting.add(
            f"A2:{end}{len(table) + 1}",
            FormulaRule(formula=[f"${flag}2=1"], fill=PatternFill("solid", fgColor="FFE1DD")),
        )
    for row in table.itertuples(index=False, name=None):
        sheet.append([safe(value) for value in row])


def excel_bytes(
    results: dict[str, Result],
    selected: str,
    filename: str,
    sheet: str = "",
    filtered: pd.DataFrame | None = None,
) -> bytes:
    """Сводка всегда относится ко всему запуску. Прогноз в книге для одной модели."""
    result = results[selected]
    if len(result.rows) > 1048575 or len(result.rows.columns) + 4 > 16384:
        raise ValueError("Превышен размер листа Excel. Выберите CSV.")
    table = transactions(result)
    stats = comparison(results)
    book = Workbook(write_only=True)
    add_sheet(book, "Все транзакции", table)
    for flag, title in [(1, "Аномальные транзакции"), (0, "Нормальные транзакции")]:
        subset = select(table, 1) if flag else table[table[FLAG] == 0]
        if len(subset):
            add_sheet(book, title, subset)
    if filtered is not None:
        add_sheet(book, "Отбор", filtered)
    if "Accuracy" in stats:
        add_sheet(book, "Метрики качества", stats.loc[:, :"Аномалии"].drop(columns="Аномалии"))
    if len(stats) > 1:
        add_sheet(book, "Сравнение моделей", stats)
    params = []
    for name, run in results.items():
        params.append(
            {
                "Файл": filename,
                "Лист": sheet,
                ALGO: name,
                "В таблицах операций": "Да" if name == selected else "Нет",
                "Настройки": str(run.detector.params),
                "Проверено": len(run.rows),
                "Обучение": len(run.detector.seen),
                "Тест": None if run.new else len(run.rows),
                "Выборка": "Новые данные" if run.new else "Тестовая",
                "Дата и время": run.date,
                "Обучение, с": run.detector.fit_seconds,
                "Прогноз, с": run.seconds,
                "Время модели, с": run.seconds + (0 if run.new else run.detector.fit_seconds),
            }
        )
    add_sheet(book, "Параметры анализа", pd.DataFrame(params))
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()


def experiment_book(parts, scores, table):
    """Десять листов одного запуска, включая все исследованные лимиты."""
    from experiment import FIXED, RANDOM, TEST, VALID, alerts

    params = []
    for name, sets in scores.items():
        for sample in [RANDOM, TEST]:
            detector = sets[sample].detector
            params.append(
                {
                    "Алгоритм": name,
                    "Тест": sample,
                    "Обучено на": len(detector.seen),
                    **detector.params,
                    "novelty": getattr(detector.estimator, "novelty", None),
                }
            )
    val = table[table.Выборка == VALID]
    test = table[table.Выборка == TEST]
    info = pd.DataFrame(
        {
            "Методика": [
                "data/creditcard.csv · уникальные операции",
                "80/20 случайно и 60/20/20 по времени",
                "Порог выбран только по валидации",
                "Отклонение = проверки минус лимит на выборку",
                "Top-K разрешает равенство по номеру строки",
                "Операции позднего теста повторяются для разных стратегий и лимитов",
            ]
        }
    )
    sheets = {
        "Описание эксперимента": info,
        "Состав выборок": parts,
        "Параметры моделей": pd.DataFrame(params),
        "Оптимальные пороги": val[val.Стратегия == FIXED],
        "Результаты валидации": val,
        "Результаты тестирования": test,
        "Сравнение стратегий": test[
            [
                "Алгоритм",
                "Лимит",
                "Стратегия",
                "TP",
                "FP",
                "FN",
                "Проверки",
                "Отклонение",
                "Precision",
                "Recall",
                "F1-score",
            ]
        ],
        "Сравнение экспериментов": table[table.Выборка != VALID],
        "Анализ лимитов": table,
        "Подозрительные операции": alerts(scores, table),
    }
    book = Workbook(write_only=True)
    for title, frame in sheets.items():
        add_sheet(book, title, frame)
    buf = BytesIO()
    book.save(buf)
    return buf.getvalue()
