"""Обучение и повторное применение моделей в рамках сеанса."""

from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from preprocessing import FEATURES, fingerprints, fit_scaler, split, validate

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
    scaler: StandardScaler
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


def train(name: str, params: dict, rows: pd.DataFrame) -> Detector:
    """Обучает детектор и его преобразование только на выбранных строках."""
    start = perf_counter()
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
    scaler = fit_scaler(rows)
    estimator.fit(scaler.transform(rows[FEATURES]))
    return Detector(name, estimator, scaler, fingerprints(rows), params, perf_counter() - start)


def predict(model: Detector, rows: pd.DataFrame, *, new: bool = True) -> Result:
    """Один вызов score_samples даёт и рейтинг, и решение по порогу sklearn."""
    validate(rows)
    if np.isin(fingerprints(rows), model.seen).any():
        raise ValueError(
            f"{model.name}: найдено совпадение с обучением. "
            "Загрузите только ранее не встречавшиеся операции."
        )
    start = perf_counter()
    values = model.scaler.transform(rows[FEATURES])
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
