"""Оценка на всех проверенных строках, независимо от фильтров панели."""

import pandas as pd
from sklearn import metrics

from models import Result

MAIN = ["Precision", "Recall", "F1-score", "Average Precision"]


def quality(result: Result) -> dict:
    if (
        getattr(result, "practical", False)
        or "Class" not in result.rows
        or result.rows.Class.isna().any()
    ):
        return {}
    y, pred = result.rows.Class, result.prediction
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    values = {
        "Precision": metrics.precision_score(y, pred, zero_division=0),
        "Recall": metrics.recall_score(y, pred, zero_division=0),
        "F1-score": metrics.f1_score(y, pred, zero_division=0),
        "Accuracy": metrics.accuracy_score(y, pred),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }
    if y.nunique() == 2:
        values["ROC-AUC"] = metrics.roc_auc_score(y, result.score)
        values["Average Precision"] = metrics.average_precision_score(y, result.score)
    return values


def comparison(results: dict[str, Result]) -> pd.DataFrame:
    records = []
    for name, result in results.items():
        records.append(
            {
                "Алгоритм": name,
                **quality(result),
                "Аномалии": int(result.prediction.sum()),
                "Доля, %": result.prediction.mean() * 100,
                "Обучено на": len(result.detector.seen),
                "Проверено": len(result.rows),
                "Обучение, с": result.detector.fit_seconds,
                "Прогноз, с": result.seconds,
            }
        )
    return pd.DataFrame(records)
