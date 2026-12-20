"""Чтение таблиц с сохранением порядка строк."""

import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook

LIMIT = 200 * 1024**2


def check_book(data: bytes) -> None:
    with ZipFile(BytesIO(data)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 600 * 1024**2:
            raise ValueError("Книга слишком велика после распаковки. Используйте CSV.")


def sheets(data: bytes) -> list[str]:
    """Возвращает только листы с ячейками."""
    check_book(data)
    with pd.ExcelFile(BytesIO(data), engine="openpyxl") as book:
        return book.sheet_names


def check_header(header: list) -> None:
    if not header or any(not isinstance(x, str) or not x.strip() for x in header):
        raise ValueError("Нужна первая строка с непустыми названиями столбцов.")
    if len(set(header)) != len(header):
        raise ValueError("Названия столбцов повторяются.")


def load_table(
    name: str,
    data: bytes,
    sheet: str | int = 0,
    sep: str | None = None,
    encoding: str | None = None,
) -> pd.DataFrame:
    """Читает CSV или сохранённые значения ячеек XLSX без вычисления формул."""
    if not data or len(data) > LIMIT:
        raise ValueError("Файл пуст или превышает 200 МБ.")
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        if encoding is None:
            try:
                encoding = "utf-8-sig"
                content = data.decode(encoding)
            except UnicodeDecodeError:
                encoding = "cp1251"
                content = data.decode(encoding)
        else:
            content = data.decode(encoding)
        if "\x00" in content:
            raise ValueError("Двоичные данные в CSV. Проверьте кодировку.")
        header = content[: content.find("\n") if "\n" in content else len(content)]
        sep = sep or (";" if ";" in header else ",")
        columns = next(csv.reader([header], delimiter=sep, strict=True), [])
        check_header(columns)
        del content
        # Парсер получает исходные байты, без создания большой копии в StringIO.
        from preprocessing import ID, suggest

        identifiers = {name: "string" for name in columns if suggest(pd.Series(name=name)) == ID}
        frame = pd.read_csv(
            BytesIO(data),
            sep=sep,
            encoding=encoding,
            skip_blank_lines=False,
            dtype=identifiers,
            keep_default_na=False,
            na_values=[""],
        )
        if not isinstance(frame.index, pd.RangeIndex):
            raise ValueError("Количество полей CSV не совпадает с заголовком.")
    elif suffix == ".xlsx":
        check_book(data)
        book = load_workbook(BytesIO(data), read_only=True)
        try:
            page = book.worksheets[sheet] if isinstance(sheet, int) else book[sheet]
            check_header(list(next(page.values, ())))
            # Проверяем также формулы в конце, которые pandas может отбросить.
            last = 1
            for row in page.iter_rows(min_row=2):
                for cell in row:
                    if cell.data_type == "f":
                        last = cell.row
        finally:
            book.close()
        frame = pd.read_excel(
            BytesIO(data),
            engine="openpyxl",
            sheet_name=sheet,
            keep_default_na=False,
            na_values=[""],
            dtype=object,
        ).infer_objects()
        if last > len(frame) + 1 or (last > 1 and frame.isna().any().any()):
            raise ValueError(
                "Есть пропуски или формулы без результата. "
                "Пересчитайте книгу в Excel и сохраните её."
            )
    else:
        raise ValueError("Поддерживаются только CSV и XLSX.")
    if frame.empty:
        raise ValueError("Нет данных под заголовком.")
    return frame
