"""Локальная панель анализа транзакций."""

import csv
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import streamlit as st
from openpyxl.utils.exceptions import IllegalCharacterError, InvalidFileException

import visualization as charts
from data_loader import LIMIT, load_table, sheets
from evaluation import comparison
from export import FLAG, ROW, SCORE, csv_bytes, excel_bytes, select, transactions
from models import DEFAULTS, FOREST, LOF, analyze, predict
from preprocessing import FEATURES, validate

LOCAL = Path("data/creditcard.csv")
PAGES = ["Главная", "Анализ данных", "Обнаружение аномалий", "Сравнение моделей", "О системе"]
st.set_page_config(page_title="Контроль транзакций", layout="wide")
state = st.session_state


def clear_results():
    for key in ["results", "report", "summary", "elapsed"]:
        state.pop(key, None)


def reset():
    clear_results()
    state.pop("trained", None)
    state.pop("origin", None)


def read_source():
    source = st.radio(
        "Источник", ["Локальный набор", "Загрузить файл"], horizontal=True, key="source"
    )
    sep = encoding = sheet = None
    if source == "Локальный набор":
        if not LOCAL.exists():
            clear_results()
            st.info("Поместите creditcard.csv в data или выберите «Загрузить файл».")
            st.stop()
        info = LOCAL.stat()
        if info.st_size > LIMIT:
            raise ValueError("Размер локального файла превышает 200 МБ.")
        identity = (LOCAL.name, info.st_mtime_ns, info.st_size)
        name = LOCAL.name
    else:
        upload = st.file_uploader("Транзакции в CSV или Excel", type=["csv", "xlsx"])
        if upload is None:
            clear_results()
            st.stop()
        name = upload.name
        identity = (name, upload.file_id, upload.size)
        if name.lower().endswith(".xlsx"):
            if state.get("book_id") != identity:
                state.pages = sheets(upload.getvalue())
                state.book_id = identity
            sheet = st.selectbox("Лист книги", state.pages)
        else:
            left, right = st.columns(2)
            sep = left.selectbox(
                "Разделитель", [None, ",", ";"], format_func=lambda v: v or "Автоматически"
            )
            encoding = right.selectbox(
                "Кодировка",
                [None, "utf-8-sig", "cp1251"],
                format_func=lambda v: v or "Автоматически",
            )
    token = (identity, sheet, sep, encoding)
    if state.get("token") != token:
        clear_results()
        with st.spinner("Читаем и проверяем таблицу…"):
            raw = LOCAL.read_bytes() if source == "Локальный набор" else upload.getvalue()
            frame = load_table(name, raw, sheet or 0, sep, encoding)
            validate(frame)
            state.duplicates = int(frame.duplicated(FEATURES).sum())
            state.frame = frame
            state.token = token
            state.pop("statistics", None)
    return name, sheet or "", state.frame


def settings(labeled: bool):
    options = list(DEFAULTS) if labeled else list(state.get("trained", {}))
    if not options:
        st.info("Для файла без Class сначала обучите модель на размеченных данных в этом сеансе.")
        return {}, True
    if len(options) == 2:
        options = ["Обе модели", *options]
    choice = st.selectbox("Алгоритм", options)
    names = [FOREST, LOF] if choice == "Обе модели" else [choice]
    reuse = not labeled
    if labeled and all(name in state.get("trained", {}) for name in names):
        reuse = st.checkbox(
            "Проверить как новые данные", help="Применить модели этого сеанса ко всем строкам."
        )
    if reuse:
        st.caption("Обучение • " + state.origin)
        return {name: state.trained[name].params for name in names}, True
    params = {}
    for name in names:
        config = DEFAULTS[name].copy()
        with st.expander(name):
            auto = st.checkbox(
                "Автоматический порог",
                key=name + "auto",
                help="Встроенное правило алгоритма вместо заданной доли.",
            )
            rate = st.number_input(
                "Ожидаемая доля, %",
                0.01,
                50.0,
                0.2,
                0.01,
                key=name + "rate",
                disabled=auto,
                help="Доля выбросов на обучении. На тесте она может отличаться.",
            )
            config["contamination"] = "auto" if auto else rate / 100
            if name == FOREST:
                config["n_estimators"] = st.slider(
                    "Число деревьев",
                    10,
                    500,
                    100,
                    10,
                    help="Больше деревьев повышает время обучения.",
                )
                config["max_samples"] = st.number_input(
                    "Строк на дерево", 2, 10000, 256, help="Размер случайной подвыборки."
                )
                config["random_state"] = st.number_input(
                    "Зерно генератора", 0, 1000000, 42, help="Фиксирует случайный выбор модели."
                )
            else:
                config["n_neighbors"] = st.slider(
                    "Число соседей", 2, 100, 20, help="Определяет размер локального окружения."
                )
                config["metric"] = st.selectbox(
                    "Расстояние",
                    ["euclidean", "manhattan"],
                    format_func=lambda v: "Евклидово" if v == "euclidean" else "Манхэттенское",
                    help="По прямой или по сумме модулей разностей.",
                )
                st.caption(
                    "До 10 000 строк обучения. Манхэттенское расстояние может требовать больше времени."
                )
        params[name] = config
    return params, False


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(
            label, f"{value:,}".replace(",", " ") if isinstance(value, int) else value, border=True
        )


def plot(fig):
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "locale": "ru"})


def overview(frame):
    cards(
        [
            ("Транзакции", len(frame)),
            ("Признаки", len(FEATURES)),
            ("Пропуски", int(frame.isna().sum().sum())),
            ("Повторы", state.duplicates),
        ]
    )
    if "Class" in frame:
        count = int(frame.Class.sum())
        cards(
            [
                ("Нормальные", len(frame) - count),
                ("Мошеннические", count),
                ("Доля мошенничества", f"{100 * count / len(frame):.3f}%"),
            ]
        )
        left, right = st.columns(2)
        with left:
            plot(charts.classes(frame))
        with right:
            plot(charts.distribution(frame.Amount, "Сумма"))
    else:
        plot(charts.distribution(frame.Amount, "Сумма"))
    st.subheader("Описательная статистика")
    if "statistics" not in state:
        state.statistics = frame.describe().T.rename(
            columns={
                "count": "Количество",
                "mean": "Среднее",
                "std": "Станд. отклонение",
                "min": "Минимум",
                "max": "Максимум",
            }
        )
    st.dataframe(state.statistics)


def download(name, sheet, model, filtered=None):
    kind = st.radio(
        "Формат", ["CSV", "Excel"] if filtered is not None else ["Excel"], horizontal=True
    )
    if kind == "Excel":
        st.caption(
            "Книга включает всю проверенную выборку выбранной модели и сводку запуска. "
            "Текущий отбор добавляется отдельным листом. Подготовка может занять несколько минут."
        )
    if st.button("Подготовить файл"):
        try:
            with st.spinner("Формируем файл…"):
                state.report = (
                    csv_bytes(filtered)
                    if kind == "CSV"
                    else excel_bytes(state.results, model, name, sheet, filtered)
                )
        except (ValueError, OSError, MemoryError, IllegalCharacterError) as exc:
            st.error(f"Не удалось сформировать файл. Попробуйте CSV. {exc}")
    if "report" in state:
        ext = "csv" if kind == "CSV" else "xlsx"
        st.download_button(
            "Скачать " + kind, state.report, f"transactions.{ext}", on_click="ignore"
        )


def detection(name, sheet):
    model = st.selectbox("Результаты модели", list(state.results))
    result = state.results[model]
    count = int(result.prediction.sum())
    cards(
        [
            ("Проверено", len(result.rows)),
            ("Аномалии", count),
            ("Доля аномалий", f"{100 * count / len(result.rows):.3f}%"),
            ("Весь запуск", f"{state.elapsed:.2f} с"),
        ]
    )
    st.caption(
        "Чем выше оценка, тем подозрительнее операция. Это не вероятность. "
        "Сравнивайте оценки только внутри одной модели."
    )
    chart = st.radio("График", ["Оценки", "Время и сумма", "Проекция PCA"], horizontal=True)
    if chart == "Оценки":
        plot(charts.distribution(result.score, "Оценка аномальности"))
    elif chart == "Проекция PCA" and len(result.rows) < 2:
        st.info("Для проекции нужны хотя бы две строки.")
    else:
        st.caption("Случайная выборка до 5 000 операций. Проекция не измеряет качество.")
        plot(charts.scatter(result, chart == "Проекция PCA"))
    left, middle, right = st.columns(3)
    group = left.selectbox("Показать", ["Аномальные", "Нормальные", "Все"])
    order = middle.selectbox("Сортировка", [SCORE, "Amount", "Time", ROW])
    direction = right.selectbox("Порядок", ["По убыванию", "По возрастанию"])
    flag = {"Аномальные": 1, "Нормальные": 0}.get(group)
    table = select(transactions(result), flag, order, direction == "По возрастанию")
    page = st.number_input("Страница", 1, max(1, (len(table) + 99) // 100), 1)
    st.caption(f"Строк в отборе — {len(table)} • до 100 на странице • 1 означает аномалию")
    visible = table.iloc[(page - 1) * 100 : page * 100].copy()
    visible.insert(1, "Статус", visible[FLAG].map({1: "🔴 Аномалия", 0: "Норма"}))
    st.dataframe(visible, hide_index=True)
    download(name, sheet, model, table)


def compare(name, sheet):
    table = state.summary
    st.dataframe(table, hide_index=True)
    for model, result in state.results.items():
        st.caption(f"{model} • {result.detector.params}")
    if "Accuracy" in table:
        cols = st.columns(len(table))
        for col, (_, row) in zip(cols, table.iterrows()):
            with col:
                plot(charts.matrix(row))
                st.write(f"Найдено {row.TP}, пропущено {row.FN}, ложных тревог {row.FP}.")
        plot(charts.bars(table))
        if "ROC-AUC" in table:
            for roc in (True, False):
                plot(charts.curves(state.results, roc))
        else:
            st.info("В выборке один класс. ROC-AUC, AP и кривые недоступны.")
        if len(table) > 1:
            for key in ["Precision", "Recall", "F1-score", "Average Precision"]:
                if key in table:
                    best = table.loc[table[key] == table[key].max(), "Алгоритм"]
                    st.write(f"**{key}** · {', '.join(best)} ({table[key].max():.4f})")
            st.caption(
                "Для сокращения ложных тревог важна точность, для уменьшения пропусков — полнота."
            )
    else:
        st.info("Без Class доступны только объёмы, число срабатываний и время.")
    for col, key in zip(st.columns(2), ["Обучение, с", "Прогноз, с"]):
        with col:
            plot(charts.bars(table, key))
    model = st.selectbox("Операции в книге", list(state.results))
    download(name, sheet, model)


def main():
    state.pop("report", None)
    with st.sidebar:
        st.subheader("Контроль транзакций")
        page = st.radio("Раздел", PAGES, key="page")
        st.divider()
        st.button("Сбросить анализ", on_click=reset, width="stretch")
    st.title("Обнаружение аномалий в транзакциях" if page == PAGES[0] else page)
    if page == PAGES[0]:
        st.write(
            "Выберите таблицу. В боковой панели укажите алгоритм и запустите анализ. "
            "Подозрительные операции требуют дополнительной проверки."
        )
    if page == PAGES[4]:
        st.markdown("""
Панель помогает отбирать операции для ручной проверки. Аномалия сама по себе не доказывает мошенничество.

**Isolation Forest** ищет операции, которые легко отделить случайными разбиениями.
**Local Outlier Factor** сравнивает плотность окружения с плотностью у соседей.
До 10 000 строк для LOF. Обе модели проверяются на одних и тех же 20% уникальных строк.

**Precision** — доля подтверждённых случаев среди тревог. **Recall** — доля найденных случаев.
**F1-score** — гармоническое среднее этих величин. **Average Precision** обобщает точность
при разной полноте. **ROC-AUC** оценивает ранжирование. **Accuracy** — общая доля верных решений,
которая может быть высокой даже при пропуске всех редких случаев.

**Файлы** до 200 МБ. CSV в UTF-8 или Windows-1251 с запятой или точкой с запятой,
XLSX с выбором листа. Числовые Time, V1–V28 и Amount обязательны, Class (0 или 1)
нужен для обучения и оценки. Для новых данных нужны те же преобразования V1–V28.
Модели хранятся до сброса или завершения сеанса. Большие книги требуют много памяти.
""")
    with st.expander("Источник данных", expanded=page == PAGES[0]):
        try:
            name, sheet, frame = read_source()
        except (
            ValueError,
            OSError,
            MemoryError,
            KeyError,
            IndexError,
            TypeError,
            BadZipFile,
            ParseError,
            csv.Error,
            InvalidFileException,
            EOFError,
        ) as exc:
            clear_results()
            st.error(f"Проверьте структуру, кодировку или целостность файла. {exc}")
            return
    st.caption(
        " • ".join(
            filter(
                None,
                [
                    name,
                    sheet,
                    f"{len(frame):,} строк",
                    f"{len(frame.columns)} столбцов",
                    "Есть разметка" if "Class" in frame else "Без разметки",
                ],
            )
        )
    )
    with st.sidebar:
        params, reuse = settings("Class" in frame)
        if state.get("configuration") != (params, reuse):
            clear_results()
            state.configuration = (params, reuse)
        run = st.button("Запустить анализ", type="primary", disabled=not params, width="stretch")
    if run:
        clear_results()
        start = perf_counter()
        with st.spinner(
            "Проверяем новые данные…" if reuse else "Обучаем модели и проверяем тестовую выборку…"
        ):
            try:
                if reuse:
                    results = {key: predict(state.trained[key], frame) for key in params}
                else:
                    results = analyze(frame, params)
                    state.trained = {k: v.detector for k, v in results.items()}
                    state.origin = " • ".join(filter(None, [name, sheet]))
                state.summary = comparison(results)
                state.results = results
                state.elapsed = perf_counter() - start
            except (ValueError, MemoryError, OverflowError) as exc:
                st.error(f"Анализ не выполнен. Проверьте данные и объём памяти. {exc}")
                return
    if page == PAGES[4]:
        return
    if "results" in state:
        label = "Новые данные" if reuse else "Тестовая выборка после исключения повторов"
        st.success(f"{label} • проверено {len(next(iter(state.results.values())).rows):,} операций")
    if page in PAGES[:2]:
        if page == PAGES[0]:
            cards(
                [
                    ("Транзакции", len(frame)),
                    ("Признаки", len(FEATURES)),
                    ("Повторы", state.duplicates),
                ]
            )
            if "results" in state:
                st.dataframe(state.summary, hide_index=True)
                st.info(
                    "Откройте «Обнаружение аномалий» для просмотра операций или «Сравнение моделей» для оценки качества."
                )
        else:
            overview(frame)
        st.subheader("Первые строки")
        st.dataframe(frame.head(10), hide_index=True)
    elif "results" not in state:
        st.info("Запустите анализ в боковой панели.")
    elif page == PAGES[2]:
        detection(name, sheet)
    else:
        compare(name, sheet)


main()
