"""Интерактивные графики. Подвыборка применяется только к диаграммам рассеяния."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation import MAIN
from models import Result

TEAL, RED, BLUE = "#087F77", "#D64942", "#425BB8"
AMOUNT_MODES = ["Все транзакции", "Только нормальные", "Только мошеннические", "Сравнение классов"]
LINES = {"Среднее значение": BLUE, "Медиана": "#884897", "95-й процентиль": "#B45B08"}


def amount_presets(amount: pd.Series) -> dict:
    """Внешние границы охватывают даже исходные значения с долями копейки."""
    low = float(Decimal(str(amount.min())).quantize(Decimal(".01"), rounding=ROUND_FLOOR))
    high = float(Decimal(str(amount.max())).quantize(Decimal(".01"), rounding=ROUND_CEILING))
    presets = {"Все суммы": (low, high)}
    for cap in (100, 500, 1000, 5000):
        if low <= cap < high:
            presets[f"От 0 до {cap:,}".replace(",", " ")] = (low, float(cap))
    for p, cap in amount.quantile([0.95, 0.99]).items():
        limit = float(Decimal(str(cap)).quantize(Decimal(".01"), rounding=ROUND_FLOOR))
        presets[f"До {round(p * 100)}-го процентиля"] = (low, limit)
    return presets


def amount_selection(frame, bounds, mode=AMOUNT_MODES[0]):
    """Возвращает только данные для графика и сводку по видимым операциям."""
    mask = frame.Amount.between(*bounds)
    labeled = "Class" in frame
    if labeled and mode in AMOUNT_MODES[1:3]:
        mask &= frame.Class.eq(int(mode == AMOUNT_MODES[2]))
    rows = frame.loc[mask, ["Amount", "Class"] if labeled else ["Amount"]]
    stats = {"Количество": len(rows), "Доля, %": 100 * len(rows) / max(len(frame), 1)}
    if not rows.empty:
        median, p95 = rows.Amount.quantile([0.5, 0.95])
        stats.update(
            {
                "Среднее значение": rows.Amount.mean(),
                "Медиана": median,
                "Максимум": rows.Amount.max(),
                "95-й процентиль": p95,
            }
        )
        if labeled:
            stats["Мошеннические"] = int(rows.Class.sum())
            stats["Мошенничество, %"] = 100 * stats["Мошеннические"] / len(rows)
    return rows, stats


def money(value):
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def amount_histogram(rows, stats, bounds, bins=60, log=True, mode=AMOUNT_MODES[0], lines=()):
    """Общие границы для классов. Логарифмической бывает только ось Plotly."""
    low, high = bounds
    if low == high:
        low, high, bins = max(0, low - 0.005), high + 0.005, 1
    edges = np.linspace(low, high, bins + 1).round(10)
    precision = max(2, int(np.ceil(-np.log10((high - low) / bins))) + 1)
    labels = [f"{x:,.{precision}f}".replace(",", " ").replace(".", ",") for x in edges]
    groups = [(mode, rows.Amount, RED if mode == AMOUNT_MODES[2] else TEAL)]
    if mode == AMOUNT_MODES[3]:
        groups = [
            ("Нормальные", rows.Amount[rows.Class == 0], TEAL),
            ("Мошеннические", rows.Amount[rows.Class == 1], RED),
        ]
    fig = go.Figure()
    peak = 1
    for name, amounts, color in groups:
        counts, _ = np.histogram(amounts, bins=edges)
        peak = max(peak, int(counts.max()))
        tips = [
            [
                labels[i],
                labels[i + 1],
                int(n),
                100 * n / max(len(amounts), 1),
                "]" if i == bins - 1 else ")",
            ]
            for i, n in enumerate(counts)
        ]
        fig.add_bar(
            x=(edges[:-1] + edges[1:]) / 2,
            y=[int(n) if n or not log else None for n in counts],
            marker_color=color,
            name=name,
            customdata=tips,
            hovertemplate="<b>"
            + name
            + "</b><br>Сумма · [%{customdata[0]}; %{customdata[1]}%{customdata[4]}"
            "<br>Операций · %{customdata[2]:,d}<br>Доля в группе · %{customdata[3]:.3f}%<extra></extra>",
        )
    for key in lines:
        fig.add_vline(
            x=stats[key],
            line_dash="dash",
            line_color=LINES[key],
            name=f"{key} · {money(stats[key])}",
            showlegend=True,
        )
    title = "Количество транзакций" + (" (логарифмическая шкала)" if log else "")
    style(fig, "Распределение сумм транзакций", "Сумма транзакции", title)
    fig.update_xaxes(range=[low, high], separatethousands=True, exponentformat="none")
    fig.update_yaxes(
        type="log" if log else "linear",
        separatethousands=True,
        exponentformat="none",
        range=[-0.35, np.log10(peak) + 0.18] if log else None,
        rangemode="tozero" if not log else None,
    )
    return fig.update_layout(
        height=510,
        barmode="group",
        bargap=0.06,
        separators=", ",
        showlegend=len(groups) > 1 or bool(lines),
        dragmode="zoom",
    )


def style(fig: go.Figure, title: str, x: str, y: str) -> go.Figure:
    return fig.update_layout(
        title=title,
        xaxis_title=x,
        yaxis_title=y,
        template="plotly_white",
        colorway=[TEAL, BLUE],
        height=360,
        margin={"t": 60, "l": 12, "r": 16, "b": 24},
        legend={"orientation": "h", "y": -0.25},
        font={"color": "#18334B"},
    )


def distribution(series: pd.Series, label: str) -> go.Figure:
    counts, edges = np.histogram(series, bins=60)
    chart = go.Figure(
        go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges), marker_color=TEAL)
    )
    return style(chart, "Распределение • " + label, label, "Число операций")


def classes(frame: pd.DataFrame) -> go.Figure:
    counts = frame.Class.value_counts().reindex([0, 1], fill_value=0)
    return style(
        go.Figure(
            go.Bar(x=["Норма", "Мошенничество"], y=counts, text=counts, marker_color=[TEAL, RED])
        ),
        "Фактические классы",
        "Класс",
        "Число операций",
    )


def scatter(result: Result, pca: bool) -> go.Figure:
    size = min(len(result.rows), 5000)
    indices = np.random.default_rng(42).choice(len(result.rows), size, replace=False)
    sample = result.rows.iloc[indices]
    if pca:
        scaled = result.detector.scaler.transform(sample)
        x, y = PCA(2, svd_solver="full").fit_transform(scaled).T
        labels = ("Проекция PCA", "Компонента 1", "Компонента 2")
    else:
        x, y = sample.Time.to_numpy(), sample.Amount.to_numpy()
        labels = ("Суммы во времени", "Время, с", "Сумма")
    fig = go.Figure()
    for flag, name, color in [(0, "Норма", TEAL), (1, "Аномалия", RED)]:
        mask = result.prediction[indices] == flag
        fig.add_scattergl(
            x=x[mask],
            y=y[mask],
            name=name,
            mode="markers",
            marker={"size": 8 if flag else 5, "opacity": 0.9 if flag else 0.45, "color": color},
            text=[f"Строка {i + 2}" for i in sample.index[mask]],
        )
    return style(fig, *labels)


def matrix(row: pd.Series) -> go.Figure:
    labels = ["Норма", "Мошенничество"]
    heat = go.Heatmap(
        z=[[row.TN, row.FP], [row.FN, row.TP]],
        y=labels,
        x=["Норма", "Аномалия"],
        text=[["TN", "FP"], ["FN", "TP"]],
        texttemplate="%{text} · %{z}",
        colorscale=["#E9F6F4", TEAL],
        showscale=False,
    )
    return style(
        go.Figure(heat).update_yaxes(autorange="reversed"), row["Алгоритм"], "Прогноз", "Факт"
    )


def curves(results: dict[str, Result], roc: bool) -> go.Figure:
    fig = go.Figure()
    for name, result in results.items():
        y = result.rows.Class
        if roc:
            horizontal, vertical, _ = roc_curve(y, result.score)
        else:
            vertical, horizontal, _ = precision_recall_curve(y, result.score)
        fig.add_scatter(x=horizontal, y=vertical, mode="lines", name=name)
    labels = (
        ("ROC-кривая", "Доля ложных тревог", "Полнота")
        if roc
        else ("Точность и полнота", "Полнота", "Точность")
    )
    return style(fig, *labels)


def bars(table: pd.DataFrame, column: str | None = None) -> go.Figure:
    fig = go.Figure()
    cols = [column] if column else [k for k in MAIN if k in table]
    for _, row in table.iterrows():
        fig.add_bar(
            name=row["Алгоритм"],
            x=cols,
            y=[row[c] for c in cols],
            text=[f"{row[c]:.4f}" for c in cols],
        )
    return style(fig, column or "Качество моделей", "", "Секунды" if column else "Значение")


def periods(parts):
    labels = parts["Выборка"]
    if "Начало, с" in parts:
        fig = go.Figure(
            go.Bar(
                y=labels,
                orientation="h",
                base=parts["Начало, с"],
                x=parts["Конец, с"] - parts["Начало, с"] + 1,
                marker_color=[TEAL, BLUE, RED],
                text=parts["Строк"],
                hovertemplate="%{y} · %{text} операций<extra></extra>",
            )
        )
        yield style(fig, "Периоды наблюдения", "Время, с", "Выборка")
    groups = [("Норма", TEAL), ("Мошенничество", RED)]
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.09,
        subplot_titles=[name for name, _ in groups],
    )
    style(fig, "Состав выборок · разные шкалы", "", "")
    for i, (name, color) in enumerate(groups, 1):
        counts = parts[name]
        fig.add_bar(
            x=counts,
            y=labels,
            orientation="h",
            name=name,
            marker_color=color,
            text=[f"{n:,}".replace(",", " ") for n in counts],
            textposition="outside",
            textfont={"size": 13, "color": "#18334B"},
            hovertemplate="%{y} · " + name + " · %{text}<extra></extra>",
            row=1,
            col=i,
        )
        fig.update_xaxes(
            range=[0, max(1, counts.max() * (1.55 if i == 1 else 1.35))],
            title_text="Операции",
            nticks=4,
            row=1,
            col=i,
        )
        fig.layout.annotations[i - 1].font.update(color=color, size=14)
    fig.update_yaxes(autorange="reversed")
    yield fig.update_layout(showlegend=False, bargap=0.45, margin_t=90)


def strategy_charts(result, current, history):
    from experiment import BASE, FIXED

    fig = distribution(result.score, "Оценка на контрольном тесте")
    for label, color in [(BASE, BLUE), (FIXED, RED)]:
        cut = current.loc[current.Стратегия == label, "Порог"].iloc[0]
        fig.add_scatter(
            x=[cut, cut],
            y=[0, max(fig.data[0].y)],
            mode="lines",
            name=f"{label} · {cut:.6g}",
            line={"color": color, "dash": "dash"},
        )
    yield fig
    for key in ["Precision", "Recall", "F1-score", "TP"]:
        fig = go.Figure()
        for strategy, group in history.groupby("Стратегия", sort=False):
            x = "Лимит" if key == "TP" else "Проверки"
            group = group.sort_values(x)
            fig.add_scatter(
                x=group[x],
                y=group[key],
                name=strategy,
                mode="markers+lines",
                text=[f"Лимит {n}" for n in group.Лимит],
            )
        label = {
            "Precision": "Точность",
            "Recall": "Полнота",
            "F1-score": "Мера F1",
            "TP": "Найдено случаев",
        }[key]
        yield style(fig, label, x, label)
    yield style(
        go.Figure(go.Bar(x=current.Стратегия, y=current.FP, text=current.FP, marker_color=RED)),
        "Ложные тревоги",
        "Стратегия",
        "Операции",
    )
    fig = go.Figure()
    metrics = ["Precision", "Recall", "F1-score"]
    for metric, color in zip(metrics, [TEAL, BLUE, "#A05216"]):
        fig.add_bar(
            name=metric, x=current.Стратегия, y=current[metric], marker_color=color,
            text=[f"{value:.1%}".replace(".", ",") if value else "" for value in current[metric]],
            textposition="outside", cliponaxis=False,
        )
    zero = current[metrics].eq(0).all(axis=1)
    for strategy in current.loc[zero, "Стратегия"]:
        fig.add_annotation(x=strategy, y=0, text="0%", showarrow=False, yshift=14)
    if zero.all() and len(current):
        fig.add_annotation(
            x=0.5, y=0.6, xref="paper", yref="paper", showarrow=False,
            text="Ни одна стратегия не выявила мошенничество.<br>Все три метрики равны нулю.",
            font={"size": 15, "color": "#18334B"},
        )
    style(fig, "Качество стратегий", "Стратегия", "Значение")
    yield fig.update_yaxes(range=[0, 1], tickformat=".0%")
