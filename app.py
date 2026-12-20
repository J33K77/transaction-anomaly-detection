"""Локальная панель анализа транзакций."""

import csv
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import pandas as pd
import streamlit as st
from openpyxl.utils.exceptions import IllegalCharacterError, InvalidFileException

import experiment as exp
import visualization as charts
from data_loader import LIMIT, load_table, sheets
from evaluation import comparison
from export import (
    FLAG,
    ROW,
    SCORE,
    csv_bytes,
    excel_bytes,
    experiment_book,
    select,
    transactions,
)
from models import DEFAULTS, FOREST, LOF, analyze, practical
from preprocessing import (
    DATE,
    FEATURE,
    MONEY,
    ROLES,
    TARGET,
    configure,
    originals,
    profile,
)

LOCAL = Path("data/creditcard.csv")
PAGES = [
    "Главная",
    "Анализ данных",
    "Обнаружение аномалий",
    "Сравнение моделей",
    "О системе",
    "Исследовательский эксперимент",
]
st.set_page_config(page_title="Контроль транзакций", layout="wide")
state = st.session_state


def clear_results():
    for key in ["results", "report", "summary", "elapsed"]:
        state.pop(key, None)


def reset():
    state.pop("study", None)
    state.pop("extra_key", None)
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
            state.profile = profile(frame)
            state.duplicates = int(frame.duplicated().sum())
            state.pop("prepared", None)
            state.uploaded = source == "Загрузить файл"
            state.frame = frame
            state.token = token
            state.pop("statistics", None)
    return name, sheet or "", state.frame


def schema(raw):
    info = st.data_editor(
        state.profile,
        hide_index=True,
        key=f"roles_{state.token}",
        disabled=["Столбец", "Тип", "Пропуски", "Уникальные"],
        column_config={
            "Роль": st.column_config.SelectboxColumn(options=list(ROLES), required=True)
        },
    )
    roles = dict(zip(info.Столбец, info.Роль))
    choices = [c for c, r in roles.items() if r in (FEATURE, DATE, MONEY)]
    selected = st.multiselect("Признаки обучения", choices, default=choices)
    cycles = st.checkbox("Циклические признаки часа и дня недели, выходной", True)
    mapping = None
    for c, role in roles.items():
        if role != TARGET:
            continue
        values = raw[c].dropna().unique().tolist()
        if len(values) != 2:
            st.warning(
                "Для разметки нужны два значения. В практическом режиме можно исключить столбец."
            )
            mapping = {}
            continue
        positive = next(
            (
                v
                for v in values
                if str(v).lower() in {"1", "1.0", "true", "fraud", "да", "мошенничество"}
            ),
            values[1],
        )
        fraud = st.selectbox(f"Мошенничество · {c}", values, index=values.index(positive))
        mapping = {v: int(v == fraud) for v in values}
        st.caption(f"Норма · {next(v for v in values if v != fraud)}")
    key = (state.token, roles, selected, mapping, cycles)
    if state.get("schema_key") != key or "prepared" not in state:
        clear_results()
        state.pop("prepared", None)
        state.pop("statistics", None)
        state.pop("amount_token", None)
        state.prepared = configure(raw, roles, selected, mapping, cycles)
        state.schema_key = key
    return state.prepared


def settings(practice):
    options = list(DEFAULTS)
    if len(options) == 2:
        options = ["Обе модели", *options]
    choice = st.selectbox("Алгоритм", options)
    names = [FOREST, LOF] if choice == "Обе модели" else [choice]
    reuse = False
    if practice and all(name in state.get("trained", {}) for name in names):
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


CUSTOM = "Пользовательский диапазон"


def set_amount_bounds(bounds):
    state.amt_slider = bounds
    state.amt_low, state.amt_high = bounds


def reset_amount():
    state.amt_preset = "Все суммы"
    set_amount_bounds(state.amount_ranges[state.amt_preset])
    state.amt_mode = charts.AMOUNT_MODES[0]
    state.amt_scale = "Логарифмическая"
    state.amt_bins = 60
    state.amt_lines = []


def sync_amount(source):
    if source == "preset":
        if state.amt_preset != CUSTOM:
            set_amount_bounds(state.amount_ranges[state.amt_preset])
        return
    state.amt_preset = CUSTOM
    if source == "slider":
        set_amount_bounds(tuple(round(v, 2) for v in state.amt_slider))
    else:
        low, high = state.amt_slider
        if state.amt_low is not None:
            low = round(state.amt_low, 2)
        if state.amt_high is not None:
            high = round(state.amt_high, 2)
        if low > high:
            low = high = low if source == "low" else high
        set_amount_bounds((low, high))


def amount_panel(frame):
    """Фильтры относятся только к распределению сумм."""
    if state.get("amount_token") != state.token:
        state.amount_token = state.token
        state.amount_ranges = charts.amount_presets(frame.Amount)
        reset_amount()
    low, high = state.amount_ranges["Все суммы"]
    st.subheader("Суммы операций")
    labeled = "Class" in frame
    controls = st.columns(3 if labeled else 2)
    controls[0].selectbox(
        "Тип шкалы",
        ["Логарифмическая", "Линейная"],
        key="amt_scale",
        help="Логарифмическая шкала по вертикали помогает увидеть редкие суммы. "
        "Равные шаги означают одинаковое увеличение в разах. Подсказки показывают реальные количества.",
    )
    controls[1].selectbox(
        "Быстрый выбор",
        [*state.amount_ranges, CUSTOM],
        key="amt_preset",
        on_change=sync_amount,
        args=("preset",),
        disabled=low == high,
    )
    if labeled:
        controls[2].selectbox("Отображаемые транзакции", charts.AMOUNT_MODES, key="amt_mode")
    left, middle, right = st.columns([3, 1, 1])
    if low < high:
        left.slider(
            "Диапазон сумм",
            low,
            high,
            step=0.01,
            format="%.2f",
            key="amt_slider",
            on_change=sync_amount,
            args=("slider",),
        )
    else:
        left.info(f"У всех операций одна сумма — {charts.money(low)}.")
    for col, label, side in [
        (middle, "Минимальная сумма", "low"),
        (right, "Максимальная сумма", "high"),
    ]:
        col.number_input(
            label,
            low,
            high,
            value=None,
            step=0.01,
            format="%.2f",
            key="amt_" + side,
            on_change=sync_amount,
            args=(side,),
            disabled=low == high,
        )
    with st.expander("Настройки графика"):
        st.slider("Количество интервалов", 10, 150, key="amt_bins")
        st.multiselect("Статистические линии", list(charts.LINES), key="amt_lines")
    st.button("Сбросить фильтры", on_click=reset_amount)
    bounds = state.amt_low, state.amt_high
    rows, stats = charts.amount_selection(frame, bounds, state.amt_mode)
    if rows.empty:
        st.info("Нет операций для выбранного диапазона и класса. Измените фильтры.")
        return
    if labeled and not stats["Мошеннические"] and state.amt_mode == charts.AMOUNT_MODES[3]:
        st.info("В этом диапазоне нет мошеннических транзакций.")
    items = [
        ("Операций", f"{len(rows):,}".replace(",", " ")),
        ("Доля от всех", f"{stats['Доля, %']:.3f}%"),
    ]
    if labeled:
        items.extend(
            [
                ("Мошеннических", f"{stats['Мошеннические']:,}".replace(",", " ")),
                ("Доля в отборе", f"{stats['Мошенничество, %']:.3f}%"),
            ]
        )
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)
    st.caption(
        "  ·  ".join(
            f"{key} — {charts.money(stats[key])}"
            for key in ["Среднее значение", "Медиана", "Максимум"]
        )
    )
    plot(
        charts.amount_histogram(
            rows,
            stats,
            bounds,
            state.amt_bins,
            state.amt_scale == "Логарифмическая",
            state.amt_mode,
            state.amt_lines,
        )
    )
    st.caption(
        "Выделите область для увеличения. Двойной щелчок вернёт исходный масштаб. "
        "Скобка ) исключает правую границу интервала, ] включает её."
    )


def overview(frame):
    cards(
        [
            ("Транзакции", len(frame)),
            ("Признаки", len(frame.attrs["features"])),
            ("Пропуски", int(frame.isna().sum().sum())),
            ("Повторы", state.duplicates),
        ]
    )
    if "Class" in frame and frame.Class.notna().all():
        count = int(frame.Class.sum())
        cards(
            [
                ("Нормальные", len(frame) - count),
                ("Мошеннические", count),
                ("Доля мошенничества", f"{100 * count / len(frame):.3f}%"),
            ]
        )
        plot(charts.classes(frame))
    if "Amount" in frame and frame.Amount.notna().any():
        amount_panel(
            frame.drop(columns="Class") if "Class" in frame and frame.Class.isna().any() else frame
        )
    st.subheader("Описательная статистика")
    if "statistics" not in state:
        state.statistics = (
            originals(frame)
            .describe()
            .T.rename(
                columns={
                    "count": "Количество",
                    "mean": "Среднее",
                    "std": "Станд. отклонение",
                    "min": "Минимум",
                    "max": "Максимум",
                }
            )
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
    options = ["Оценки"]
    if {"Time", "Amount"} <= set(result.rows):
        options.append("Время и сумма")
    if result.detector.estimator.n_features_in_ >= 2:
        options.append("Проекция PCA")
    chart = st.radio("График", options, horizontal=True)
    if chart == "Оценки":
        plot(charts.distribution(result.score, "Оценка аномальности"))
    elif chart == "Проекция PCA" and len(result.rows) < 2:
        st.info("Для проекции нужны хотя бы две строки.")
    else:
        st.caption("Случайная выборка до 5 000 операций. Проекция не измеряет качество.")
        plot(charts.scatter(result, chart == "Проекция PCA"))
    left, middle, right = st.columns(3)
    group = left.selectbox("Показать", ["Аномальные", "Нормальные", "Все"])
    data = transactions(result)
    order = middle.selectbox("Сортировка", [SCORE, *data.columns.drop(SCORE)])
    direction = right.selectbox("Порядок", ["По убыванию", "По возрастанию"])
    flag = {"Аномальные": 1, "Нормальные": 0}.get(group)
    table = select(data, flag, order, direction == "По возрастанию")
    page = st.number_input("Страница", 1, max(1, (len(table) + 99) // 100), 1)
    st.caption(f"Строк в отборе — {len(table)} • до 100 на странице • 1 означает аномалию")
    visible = table.iloc[(page - 1) * 100 : page * 100].copy()
    visible.insert(1, "Статус", visible[FLAG].map({1: "🔴 Аномалия", 0: "Норма"}))
    st.dataframe(visible, hide_index=True)
    if len(visible):
        with st.expander("Карточка операции"):
            number = st.selectbox("Строка файла", visible[ROW].tolist())
            st.dataframe(visible.loc[visible[ROW] == number].T.astype(str))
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
        st.info("В этом режиме доступны только объёмы, число срабатываний и время.")
    for col, key in zip(st.columns(2), ["Обучение, с", "Прогноз, с"]):
        with col:
            plot(charts.bars(table, key))
    model = st.selectbox("Операции в книге", list(state.results))
    download(name, sheet, model)


def research():
    st.write(
        "Сколько случаев можно найти при ограниченной очереди ручной проверки? "
        "Сравниваем случайный тест 80/20 с отдельным тестом 60/20/20. По умолчанию используется data/creditcard.csv."
    )
    st.caption(
        "Первые 60% служат для обучения, следующие 20% для выбора порога, последние 20% для оценки. "
        "Операции одной секунды остаются вместе. Лимит действует на всю выборку."
    )
    current_file = "prepared" in state and st.checkbox(
        "Использовать таблицу и роли с главной страницы", value=state.get("uploaded", False)
    )
    if not current_file and not exp.SOURCE.exists():
        st.error("Для исследования нужен data/creditcard.csv с Time и Class.")
        return
    left, right = st.columns(2)
    choice = left.selectbox("Модели исследования", ["Обе модели", FOREST, LOF])
    names = tuple(DEFAULTS) if choice == "Обе модели" else (choice,)
    k = right.selectbox("Лимит проверок", [*exp.LIMITS, "Свой лимит"], index=2)
    if isinstance(k, str):
        k = st.number_input("Количество проверок", 1, 1000000, 100)
    if current_file:
        key = (state.schema_key, names)
        st.caption("При отсутствии времени используется случайное разбиение 60/20/20.")
    else:
        info = exp.SOURCE.stat()
        key = (info.st_mtime_ns, info.st_size, names)
    if state.get("study_key") != key:
        state.pop("study", None)
    if st.button("Запустить эксперимент", type="primary"):
        try:
            with st.spinner("Сравниваем модели на двух независимых разбиениях…"):
                if "study" not in state:
                    parts, scores = exp.run(
                        state.prepared if current_file else exp.original(), names
                    )
                    state.pop("extra_key", None)
                    state.study = (parts, scores, exp.evaluate(scores))
                    state.study_key = key
        except (ValueError, OSError, MemoryError) as exc:
            st.error(f"Проверьте исходную таблицу и объём памяти. {exc}")
            return
    if "study" not in state:
        return
    parts, scores, table = state.study
    if k not in exp.LIMITS:
        if state.get("extra_key") != (key, k):
            state.extra = exp.evaluate(scores, [k])
            state.extra_key = (key, k)
        table = pd.concat([table, state.extra], ignore_index=True)
    st.caption(
        "Оценки сохранены в сеансе. Смена лимита не требует переобучения. "
        "Порог фиксируется по валидации. Top-K выбирает первые K по рейтингу."
    )
    total = len(state.prepared) if current_file else None
    if total is not None:
        st.caption(f"Исключено повторов по выбранным признакам · {total - parts.Строк.sum()}")
    if "Начало, с" not in parts:
        st.info("Случайное стратифицированное разбиение 60/20/20.")
    for algorithm, samples in scores.items():
        for sample in (exp.RANDOM, exp.TEST):
            dropped = samples[sample].detector.scaler.dropped
            if dropped:
                st.warning(
                    f"{algorithm} · {sample} · исключены пустые или постоянные признаки · "
                    + ", ".join(dropped)
                )
    st.dataframe(parts, hide_index=True)
    for col, fig in zip(st.columns(2), charts.periods(parts)):
        with col:
            plot(fig)
    subset = table[table.Лимит == k]
    late = subset[subset.Выборка == exp.TEST]
    st.subheader("Стратегии на контрольной выборке")
    st.caption(
        "Отклонение от лимита со знаком плюс означает превышение, со знаком минус — свободные проверки."
    )
    st.dataframe(late, hide_index=True)
    model = st.selectbox("Модель для графиков", names)
    current = late[late.Алгоритм == model]
    base, fixed, top = [row for _, row in current.iterrows()]
    cards(
        [
            ("Лимит", k),
            ("Порог по валидации", f"{fixed.Порог:.6f}"),
            ("Проверки по порогу", int(fixed.Проверки)),
            ("Найдено по порогу", int(fixed.TP)),
        ]
    )
    st.write(
        f"По сравнению со стандартным порогом изменение числа находок составляет {fixed.TP - base.TP:+d}, "
        f"ложных тревог {fixed.FP - base.FP:+d}. Отклонение от лимита {fixed.Отклонение:+d}. "
        f"Top-K выявил {top.TP} случаев за {top.Проверки} проверок."
    )
    st.caption(
        "Графики разных лимитов предназначены для отчёта. Результаты теста не используются для настройки."
    )
    history = table[(table.Алгоритм == model) & (table.Выборка == exp.TEST)]
    for i, fig in enumerate(charts.strategy_charts(scores[model][exp.TEST], current, history)):
        if i % 2 == 1:
            columns = st.columns(2)
        with st.container() if not i else columns[(i - 1) % 2]:
            plot(fig)
    strategy = st.selectbox("Стратегия для матрицы", current.Стратегия.tolist())
    plot(charts.matrix(current[current.Стратегия == strategy].iloc[0]))
    st.subheader("Сравнение экспериментов")
    st.dataframe(subset[subset.Выборка != exp.VALID], hide_index=True)
    old = subset[(subset.Выборка == exp.RANDOM) & (subset.Алгоритм == model)].iloc[0]
    st.write(
        f"При стандартном пороге полнота на случайном тесте {old.Recall:.1%}, "
        f"на контрольном {base.Recall:.1%}. Изменились и обучение, и состав теста. "
        "Эффект порога оценивайте внутри позднего теста."
    )
    with st.expander("Результаты валидации"):
        st.dataframe(subset[subset.Выборка == exp.VALID], hide_index=True)
    st.download_button(
        "Скачать CSV по всем лимитам", csv_bytes(table), "experiment_results.csv", on_click="ignore"
    )
    if st.button("Подготовить Excel по всем лимитам"):
        with st.spinner("Создаём книгу…"):
            data = experiment_book(parts, scores, table)
        st.download_button("Скачать Excel", data, "experiment_results.xlsx", on_click="ignore")


def main():
    state.pop("report", None)
    with st.sidebar:
        st.subheader("Контроль транзакций")
        page = st.radio("Раздел", PAGES, key="page")
        # Сохраняем значения скрытых виджетов между разделами Streamlit.
        if page != PAGES[1]:
            for key in list(state):
                if key.startswith("amt_"):
                    state[key] = state[key]
        st.divider()
        st.button("Сбросить анализ", on_click=reset, width="stretch")
    st.title("Обнаружение аномалий в транзакциях" if page == PAGES[0] else page)
    if page == PAGES[5]:
        research()
        return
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
XLSX с выбором листа. Назначьте роли столбцов и выберите признаки. Для исследования укажите фактический класс.
Для повторного применения нужны те же признаки и единицы измерения.
Модели хранятся до сброса или завершения сеанса. Большие книги требуют много памяти.
""")
    with st.expander("Источник данных", expanded=page == PAGES[0]):
        try:
            name, sheet, raw = read_source()
            frame = schema(raw)
            if len(frame) < 2 and "trained" not in state:
                st.error("Для обучения нужны минимум две строки.")
                return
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
                    f"{len(raw.columns)} столбцов",
                    "Есть разметка" if "Class" in frame else "Без разметки",
                ],
            )
        )
    )
    with st.sidebar:
        modes = ["Практический", "Исследовательский"]
        mode = st.radio("Режим", modes, index=int("Class" in frame))
        practice = mode == modes[0]
        limit = None
        if practice and st.radio("Стратегия", [exp.BASE, exp.TOP]) == exp.TOP:
            limit = st.number_input("Количество проверок", 1, len(frame), min(100, len(frame)))
        if not practice:
            st.caption(
                "Случайный тест 80/20. Для подбора порога откройте «Исследовательский эксперимент»."
            )
        params, reuse = settings(practice)
        if state.get("configuration") != (params, reuse, mode, limit):
            clear_results()
            state.configuration = (params, reuse, mode, limit)
        run = st.button("Запустить анализ", type="primary", disabled=not params, width="stretch")
    if run:
        clear_results()
        start = perf_counter()
        with st.spinner(
            "Проверяем новые данные…" if reuse else "Обучаем модели и оцениваем операции…"
        ):
            try:
                if practice:
                    results = practical(frame, params, state.trained if reuse else None, limit)
                else:
                    results = analyze(frame, params)
                if not reuse:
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
        for model, result in state.results.items():
            if result.detector.scaler.dropped:
                st.warning(
                    model
                    + " · исключены пустые или постоянные признаки · "
                    + ", ".join(result.detector.scaler.dropped)
                )
        label = (
            "Все операции"
            if practice
            else f"Тестовая выборка · исключено повторов {frame.duplicated(list(frame.attrs['features'])).sum()}"
        )
        st.success(f"{label} • проверено {len(next(iter(state.results.values())).rows):,} операций")
    if page in PAGES[:2]:
        if page == PAGES[0]:
            cards(
                [
                    ("Транзакции", len(frame)),
                    ("Признаки", len(frame.attrs["features"])),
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
        st.dataframe(raw.head(10), hide_index=True)
    elif "results" not in state:
        st.info("Запустите анализ в боковой панели.")
    elif page == PAGES[2]:
        detection(name, sheet)
    else:
        compare(name, sheet)


main()
