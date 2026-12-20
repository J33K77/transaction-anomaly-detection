"""Сравнение случайного и хронологического тестов без настройки по тестовым меткам."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_loader import load_table
from evaluation import comparison
from models import DEFAULTS, analyze, predict, train
from preprocessing import chronological, configured, split

SOURCE = Path("data/creditcard.csv")
LIMITS = (25, 50, 100, 200, 500)
BASE, FIXED, TOP = "Стандартный", "По валидации", "Top-K"
RANDOM, VALID, TEST = "Случайный тест", "Валидация", "Контрольный тест"


def rank(score, index):
    return np.lexsort((np.asarray(index), -np.asarray(score)))


def top_k(score, index, k):
    if k < 1:
        raise ValueError("Лимит должен быть положительным.")
    mask = np.zeros(len(score), dtype=int)
    mask[rank(score, index)[:k]] = 1
    return mask


def optimize(score, labels, k):
    """Проверяем только полные группы равных оценок. При равном TP берём первый максимум."""
    if k < 1 or not len(score):
        raise ValueError("Нужны оценки и положительный лимит.")
    score = np.asarray(score)
    order = np.argsort(-score, kind="stable")
    values = score[order]
    ends = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    ends = ends[ends < k]
    hits = np.cumsum(np.asarray(labels)[order])[ends]
    if not hits.any():
        return np.nextafter(values[0], np.inf)
    return values[ends[hits.argmax()]]


def run(frame, names=tuple(DEFAULTS)):
    """Независимые модели двух экспериментов. Оценки можно повторно использовать."""
    frame = configured(frame)
    timed = "Time" in frame
    if timed:
        training, validation, test = chronological(frame)
    else:
        from sklearn.model_selection import train_test_split

        pool, test = split(frame)
        training, validation = train_test_split(
            pool, test_size=0.25, random_state=42, stratify=pool.Class
        )
    parts = []
    for label, rows in zip(["Обучение", VALID, TEST], [training, validation, test]):
        fraud = int(rows.Class.sum())
        axis = rows.Time if timed else None
        if timed and axis.dtype.kind == "M":
            axis = (axis - pd.Timestamp("1970-01-01")).dt.total_seconds()
        parts.append(
            {
                "Выборка": label,
                "Строк": len(rows),
                "Норма": len(rows) - fraud,
                "Мошенничество": fraud,
                "Мошенничество, %": 100 * fraud / len(rows),
                **({"Начало, с": axis.min(), "Конец, с": axis.max()} if timed else {}),
            }
        )
    parts = pd.DataFrame(parts)
    parts["Доля, %"] = 100 * parts.Строк / parts.Строк.sum()
    random = analyze(frame, {name: DEFAULTS[name] for name in names})
    scores = {}
    for name in names:
        model = train(name, DEFAULTS[name], training)
        scores[name] = {
            VALID: predict(model, validation, new=False),
            TEST: predict(model, test, new=False),
            RANDOM: random[name],
        }
    return parts, scores


def evaluate(scores, limits=LIMITS):
    """Для каждого бюджета сначала фиксируем порог, затем оцениваем стратегии."""
    records = []
    for name, sets in scores.items():
        val = sets[VALID]
        for k in limits:
            start = perf_counter()
            threshold = optimize(val.score, val.rows.Class, k)
            elapsed = perf_counter() - start
            for sample, result in sets.items():
                top = top_k(result.score, result.rows.index, k)
                found = int(top @ result.rows.Class.to_numpy())
                strategies = [(BASE, result.prediction, -result.detector.estimator.offset_, ">")]
                if sample != RANDOM:
                    strategies.extend(
                        [
                            (FIXED, (result.score >= threshold).astype(int), threshold, "≥"),
                            (TOP, top, None, ""),
                        ]
                    )
                for strategy, pred, cut, sign in strategies:
                    stats = comparison({name: replace(result, prediction=pred)}).iloc[0].to_dict()
                    checks = int(pred.sum())
                    records.append(
                        {
                            "Выборка": sample,
                            "Стратегия": strategy,
                            "Лимит": k,
                            "Проверки": checks,
                            "Отклонение": checks - k,
                            "Условие": sign,
                            "Порог": cut,
                            **stats,
                            "Подбор, с": elapsed if strategy == FIXED else 0.0,
                            "Precision@K": found / int(top.sum()),
                            "Recall@K": found / max(1, int(result.rows.Class.sum())),
                            "Найдено Top-K": found,
                            "Проверок на TP": checks / stats["TP"] if stats["TP"] else None,
                        }
                    )
    return pd.DataFrame(records)


def alerts(scores, table):
    """Операции позднего теста с сохранением исходной нумерации."""
    from export import transactions

    chunks = []
    for _, row in table[table.Выборка == TEST].iterrows():
        result = scores[row.Алгоритм][TEST]
        mask = result.prediction
        if row.Стратегия == FIXED:
            mask = result.score >= row.Порог
        elif row.Стратегия == TOP:
            mask = top_k(result.score, result.rows.index, row.Лимит)
        ids = rank(result.score, result.rows.index)[: int(mask.sum())]
        subset = replace(
            result,
            rows=result.rows.iloc[ids],
            score=result.score[ids],
            prediction=np.ones(len(ids), dtype=int),
        )
        chunks.append(transactions(subset).assign(Стратегия=row.Стратегия, Лимит=row.Лимит))
    return pd.concat(chunks, ignore_index=True)


def original():
    return load_table(SOURCE.name, SOURCE.read_bytes())


if __name__ == "__main__":
    from export import csv_bytes, experiment_book

    folder = Path("results")
    folder.mkdir(exist_ok=True)
    parts, scores = run(original())
    table = evaluate(scores)
    (folder / "experiment_results.csv").write_bytes(csv_bytes(table))
    print(parts.to_string(index=False), flush=True)
    print(
        table.loc[
            (table.Выборка != VALID) & ((table.Лимит == 100) | (table.Стратегия != BASE)),
            [
                "Алгоритм",
                "Стратегия",
                "Лимит",
                "Проверки",
                "TP",
                "FP",
                "FN",
                "Precision",
                "Recall",
                "F1-score",
                "Average Precision",
                "ROC-AUC",
                "Порог",
            ],
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    (folder / "experiment_results.xlsx").write_bytes(experiment_book(parts, scores, table))
