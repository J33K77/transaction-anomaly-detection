"""Интерактивные графики. Подвыборка применяется только к диаграммам рассеяния."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation import MAIN
from models import Result
from preprocessing import FEATURES

TEAL, RED, BLUE = "#087F77", "#D64942", "#425BB8"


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
        scaled = result.detector.scaler.transform(sample[FEATURES])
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
