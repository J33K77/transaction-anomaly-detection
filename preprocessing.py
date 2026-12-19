"""Единые правила подготовки CSV и Excel."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def validate(frame: pd.DataFrame) -> None:
    """Отказываемся от неоднозначных исправлений и удаления неполных строк."""
    missing = sorted(set(FEATURES) - set(frame))
    extra = sorted(set(frame) - set(FEATURES) - {"Class"})
    errors = []
    if missing:
        errors.append("Отсутствуют: " + ", ".join(missing))
    if extra:
        errors.append("Лишние столбцы: " + ", ".join(extra))
    if frame.empty or not frame.columns.is_unique:
        errors.append("Нет строк или повторяются заголовки.")
    if errors:
        raise ValueError(". ".join(errors))
    for name, col in frame.items():
        if col.isna().any():
            errors.append(f"{name} — пропуски ({col.isna().sum()})")
        elif col.dtype.kind not in "iuf":
            errors.append(f"{name} — нужны числа с десятичной точкой")
        elif not np.isfinite(col).all():
            errors.append(f"{name} — бесконечность")
        elif name == "Class" and not col.isin([0, 1]).all():
            errors.append("Class — допустимы только 0 и 1")
        elif name in ("Amount", "Time") and col.min() < 0:
            errors.append(f"{name} — отрицательные значения")
    if errors:
        raise ValueError(". ".join(errors))


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Исключаем повторы до разбиения, сохраняя индексы первых записей."""
    validate(frame)
    if "Class" not in frame:
        raise ValueError("Для обучения нужен Class.")
    unique = frame.drop_duplicates(FEATURES)
    if len(unique) != len(frame.drop_duplicates()):
        raise ValueError("Одинаковые признаки имеют противоречивые метки Class.")
    if len(unique) < 10 or unique.Class.value_counts().min() < 2:
        raise ValueError(
            "Нужно от 10 уникальных строк и от двух примеров каждого представленного класса."
        )
    return train_test_split(unique, test_size=0.2, random_state=42, stratify=unique.Class)


def fit_scaler(train: pd.DataFrame) -> StandardScaler:
    """Уравнивает масштабы всех признаков для расчёта расстояний."""
    return StandardScaler().fit(train[FEATURES])


def fingerprints(frame: pd.DataFrame) -> np.ndarray:
    """Отпечатки признаков для проверки пересечения с обучением после обмена через Excel."""
    values = frame[FEATURES].to_numpy(dtype=float).round(10)
    values[values == 0] = 0.0
    return pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy()
