"""Обучение и повторное применение моделей в рамках сеанса."""

from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from preprocessing import Preparation, configured, fingerprints, split

FOREST = "Isolation Forest"
LOF = "Local Outlier Factor"
LOF_LIMIT = 10000
DEFAULTS = {
    FOREST: {"n_estimators": 100, "max_samples": 256, "random_state": 42, "contamination": 0.002},
    LOF: {"n_neighbors": 20, "metric": "euclidean", "contamination": 0.002},
}


@dataclass
class Detector:
    name: str
    estimator: IsolationForest | LocalOutlierFactor
    scaler: Preparation
    seen: np.ndarray
    params: dict
    fit_seconds: float


@dataclass
class Result:
    detector: Detector
    rows: pd.DataFrame
    prediction: np.ndarray
    score: np.ndarray
    seconds: float
    new: bool
    date: datetime
    practical: bool = False
    limit: int | None = None


def train(name: str, params: dict, rows: pd.DataFrame) -> Detector:
    """Обучает детектор и его преобразование только на выбранных строках."""
    start = perf_counter()
    rows = configured(rows)
    if len(rows) < 2:
        raise ValueError("Для обучения нужны минимум две строки.")
    params = params.copy()
    if name == LOF:
        if len(rows) > LOF_LIMIT:
            rows = rows.sample(LOF_LIMIT, random_state=42)
        params["n_neighbors"] = min(params["n_neighbors"], len(rows) - 1)
        estimator = LocalOutlierFactor(novelty=True, **params)
    elif name == FOREST:
        params["max_samples"] = min(params["max_samples"], len(rows))
        estimator = IsolationForest(**params)
    else:
        raise ValueError("Неизвестный алгоритм.")
    scaler = Preparation(rows)
    estimator.fit(scaler.fit_values)
    del scaler.fit_values
    return Detector(name, estimator, scaler, fingerprints(rows), params, perf_counter() - start)


def predict(model: Detector, rows: pd.DataFrame, *, new: bool = True) -> Result:
    """Один вызов score_samples даёт и рейтинг, и решение по порогу sklearn."""
    missing = set(model.scaler.names.values()) - {rows.attrs.get("raw", {}).get(c, c) for c in rows}
    if missing:
        raise ValueError("Отсутствуют признаки: " + ", ".join(sorted(missing)))
    rows = configured(rows)
    start = perf_counter()
    values = model.scaler.transform(rows, check=new)
    if new and np.isin(fingerprints(rows, model.scaler.features), model.seen).any():
        raise ValueError(
            f"{model.name}: найдено совпадение с обучением. "
            "Загрузите только ранее не встречавшиеся операции."
        )
    score = -model.estimator.score_samples(values)
    prediction = (score > -model.estimator.offset_).astype(int)
    return Result(model, rows, prediction, score, perf_counter() - start, new, datetime.now())


def analyze(frame: pd.DataFrame, settings: dict) -> dict[str, Result]:
    """Общий тестовый набор для всех выбранных моделей."""
    training, test = split(frame)
    return {
        name: predict(train(name, params, training), test, new=False)
        for name, params in settings.items()
    }


def practical(frame, settings, trained=None, limit=None):
    from experiment import top_k

    rows = configured(frame)
    results = {}
    for name, params in settings.items():
        if trained is not None:
            result = predict(trained[name], rows)
            result.practical = True
        else:
            model = train(name, params, rows)
            start = perf_counter()
            if name == LOF:
                positions = np.arange(len(rows))
                if len(rows) > LOF_LIMIT:
                    positions = pd.Series(positions).sample(LOF_LIMIT, random_state=42).to_numpy()
                score = np.empty(len(rows))
                score[positions] = -model.estimator.negative_outlier_factor_
                rest = np.setdiff1d(np.arange(len(rows)), positions)
                if len(rest):
                    score[rest] = -model.estimator.score_samples(
                        model.scaler.transform(rows.iloc[rest])
                    )
            else:
                score = -model.estimator.score_samples(model.scaler.transform(rows))
            pred = (score > -model.estimator.offset_).astype(int)
            result = Result(
                model, rows, pred, score, perf_counter() - start, False, datetime.now(), True
            )
        if limit is not None:
            result.prediction = top_k(result.score, rows.index, limit)
            result.limit = limit
        results[name] = result
    return results
