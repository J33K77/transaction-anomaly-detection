"""Единые правила подготовки CSV и Excel."""

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def validate(frame: pd.DataFrame) -> None:
    """Строгая проверка эталонного набора Credit Card для старых вызовов."""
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


def unique_labeled(frame: pd.DataFrame) -> pd.DataFrame:
    """Исключаем повторы до разбиения, сохраняя индексы первых записей."""
    frame = configured(frame)
    if (
        "Class" not in frame
        or not frame.Class.isin([0, 1]).all()
        or frame.Class.isna().any()
        or frame.Class.nunique() != 2
    ):
        raise ValueError("Для исследования нужны оба класса без пропусков.")
    keys = list(frame.attrs["features"])
    unique = frame.drop_duplicates(keys)
    if len(unique) != len(frame.drop_duplicates(keys + ["Class"])):
        raise ValueError("Одинаковые признаки имеют противоречивые метки Class.")
    return unique


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique = unique_labeled(frame)
    if len(unique) < 10 or unique.Class.value_counts().min() < 2:
        raise ValueError(
            "Нужно от 10 уникальных строк и от двух примеров каждого представленного класса."
        )
    return train_test_split(unique, test_size=0.2, random_state=42, stratify=unique.Class)


def fit_scaler(train: pd.DataFrame) -> StandardScaler:
    """Уравнивает масштабы всех признаков для расчёта расстояний."""
    return StandardScaler().fit(train[FEATURES])


def fingerprints(frame: pd.DataFrame, features=None) -> np.ndarray:
    """Отпечатки признаков для проверки пересечения с обучением после обмена через Excel."""
    values = frame[list(features or frame.attrs.get("features", FEATURES))].copy()
    for col in values.select_dtypes(include="number"):
        values[col] = values[col].astype(float).round(10) + 0.0
    return pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy()


def chronological(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Ближайшие к 60% и 80% границы между разными секундами."""
    ordered = unique_labeled(frame)
    if "Time" not in ordered or ordered.Time.isna().any():
        raise ValueError("Для временного эксперимента требуется полное корректное время.")
    ordered = ordered.sort_values("Time", kind="stable")
    cuts = np.flatnonzero(ordered.Time.to_numpy()[1:] != ordered.Time.to_numpy()[:-1]) + 1
    possible = cuts[:-1][cuts[:-1] >= 2]
    if not len(possible):
        raise ValueError("Нужны три периода с разным Time и минимум две строки обучения.")
    a = possible[np.argmin(abs(possible - len(ordered) * 0.6))]
    later = cuts[cuts > a]
    b = later[np.argmin(abs(later - len(ordered) * 0.8))]
    return ordered.iloc[:a], ordered.iloc[a:b], ordered.iloc[b:]


FEATURE, ID, MONEY, DATE, TARGET, OMIT = ROLES = (
    "Признак",
    "Идентификатор",
    "Сумма",
    "Дата и время",
    "Фактический класс",
    "Исключить",
)


def suggest(col):
    key = re.sub(r"[\W_]", "", str(col.name).lower())
    if key in {
        "class",
        "fraud",
        "isfraud",
        "fraudflag",
        "label",
        "target",
        "класс",
        "мошенничество",
    }:
        return TARGET
    if (
        key in {"id", "uuid", "номер", "идентификатор"}
        or key.endswith(("tionid", "erid", "txid", "txnid", "cardid", "accountid"))
        or str(col.name).lower().endswith("_id")
    ):
        return ID
    if any(word in key for word in ("amount", "сумм", "price")) or key in {"amt", "sum"}:
        return MONEY
    if col.dtype.kind == "M" or any(
        word in key for word in ("date", "time", "дата", "время", "createdat")
    ):
        return DATE
    if col.dtype.kind in "OU" or pd.api.types.is_string_dtype(col.dtype):
        sample = col.dropna().head(100).astype(str)
        if (
            len(sample)
            and sample.str.match(r"^(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{1,2}:\d\d)").all()
        ):
            return DATE
    return FEATURE


def profile(frame):
    return pd.DataFrame(
        [
            {
                "Столбец": name,
                "Тип": str(col.dtype),
                "Пропуски": col.isna().sum(),
                "Уникальные": col.nunique(),
                "Роль": suggest(col),
            }
            for name, col in frame.items()
        ]
    )


def temporal(col):
    if col.dtype.kind in "iuf":
        return col.replace([np.inf, -np.inf], np.nan)
    text = col.astype("string")
    clock = text.str.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?")
    text = text.mask(clock.fillna(False), "1970-01-01 " + text)
    return pd.to_datetime(text, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def configure(frame, roles=None, selected=None, mapping=None, cycles=True):
    roles = roles if roles is not None else {c: suggest(frame[c]) for c in frame}
    if mapping and (len(mapping) != 2 or set(mapping.values()) != {0, 1}):
        raise ValueError("Назначьте норму и мошенничество разным значениям.")
    if set(roles) != set(frame) or not frame.columns.is_unique or frame.empty:
        raise ValueError("Проверьте заголовки и роли столбцов.")
    # Keep raw values, reserving internal aliases for the existing charts and metrics.
    raw = {}
    for c in frame:
        alias = c
        if c in ("Time", "Amount", "Class"):
            alias = "_" + c
            while alias in frame:
                alias = "_" + alias
        raw[alias] = c
    out = frame.rename(columns={v: k for k, v in raw.items()})
    features = {}
    for key, name in raw.items():
        role = roles[name]
        col = frame[name]
        if role == TARGET:
            if "Class" in out:
                raise ValueError("Выберите один фактический класс.")
            out["Class"] = col.map(mapping if mapping is not None else {0: 0, 1: 1})
        if role == DATE and "Time" not in out:
            out["Time"] = temporal(col)
        if role == MONEY and "Amount" not in out:
            out["Amount"] = pd.to_numeric(col, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if role in (FEATURE, MONEY, DATE) and (selected is None or name in selected):
            features[key] = role
    if not features:
        raise ValueError("Выберите хотя бы один признак для анализа.")
    out.attrs.update(raw=raw, features=features, cycles=cycles)
    return out


def configured(frame):
    if "features" in frame.attrs:
        return frame
    if (
        set(FEATURES) <= set(frame)
        and set(frame) <= set(FEATURES + ["Class"])
        and all(frame[c].dtype.kind in "iuf" for c in FEATURES)
    ):
        frame = frame.copy(deep=False)
        frame.attrs.update(
            features={c: suggest(frame[c]) for c in FEATURES},
            raw={c: c for c in frame},
            cycles=True,
        )
        return frame
    return configure(frame)


def originals(rows):
    raw = rows.attrs.get("raw")
    if raw is None:
        return rows
    return rows[[c for c in raw if c in rows]].rename(columns=raw)


def kind(col, role):
    if role == DATE:
        if col.dtype.kind in "iuf":
            return "elapsed"
        if col.dropna().astype(str).str.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?").all():
            return "clock"
        return "date"
    if col.dtype.kind == "b" or (
        col.dtype.kind == "O" and pd.api.types.infer_dtype(col) == "boolean"
    ):
        return "bool"
    if role == MONEY or col.dtype.kind in "iuf":
        return "number"
    return "category"


class Preparation:
    def __init__(self, rows):
        self.features = rows.attrs["features"]
        self.names = {c: rows.attrs["raw"][c] for c in self.features}
        self.cycles = rows.attrs["cycles"]
        self.kinds = {c: kind(rows[c], role) for c, role in self.features.items()}
        self.dropped = []
        self.encoders = {}
        self.outputs = {}
        self.numeric = StandardScaler()
        self.fit_values = self._convert(rows, True)
        categories = {self.names[c] for c in self.encoders}
        self.feature_names_out = [
            item for name, items in self.outputs.items() if name not in categories for item in items
        ]
        for c in self.encoders:
            self.feature_names_out.extend(self.outputs[self.names[c]])

    def _convert(self, rows, fit):
        numeric, encoded = {}, []
        for c, typ in self.kinds.items():
            name = self.names[c]
            if not fit and name in self.dropped:
                continue
            col = rows[c]
            if typ == "category":
                col = col.astype("string")
            elif typ in ("date", "clock"):
                col = temporal(col)
            else:
                col = (
                    pd.to_numeric(col, errors="coerce")
                    .astype(float)
                    .replace([np.inf, -np.inf], np.nan)
                )
            if fit and col.nunique() < 2:
                self.dropped.append(name)
                continue
            if not fit and rows[c].notna().any() and not col.notna().any():
                raise ValueError(f"{name} — несовместимые значения.")
            if typ == "category":
                values = col.to_numpy(dtype=object, na_value=np.nan).reshape(-1, 1)
                if fit:
                    self.encoders[c] = OneHotEncoder(
                        handle_unknown="ignore", max_categories=32, sparse_output=False
                    ).fit(values)
                    self.outputs[name] = self.encoders[c].get_feature_names_out([name]).tolist()
                encoded.append(self.encoders[c].transform(values))
            elif typ in ("date", "clock"):
                if typ == "date" or not self.cycles:
                    numeric[c] = (col - pd.Timestamp("1970-01-01")).dt.total_seconds()
                if self.cycles:
                    day = col.dt.day_of_week
                    hour = col.dt.hour + col.dt.minute / 60 + col.dt.second / 3600
                    phases = [("hour", hour / 24)]
                    if typ == "date":
                        phases.append(("weekday", day / 7))
                        numeric[c, "weekend"] = (day >= 5).astype(float).where(col.notna())
                    for unit, phase in phases:
                        numeric[c, unit, "sin"] = np.sin(2 * np.pi * phase)
                        numeric[c, unit, "cos"] = np.cos(2 * np.pi * phase)
            else:
                numeric[c] = col
        if numeric:
            data = pd.DataFrame(numeric, index=rows.index)
            data.columns = pd.Index(list(numeric), tupleize_cols=False)
            if fit:
                self.columns = [key for key in numeric if numeric[key].nunique() > 1]
                for key in self.columns:
                    source, *suffix = key if isinstance(key, tuple) else (key,)
                    name = self.names[source]
                    self.outputs.setdefault(name, []).append("_".join([name, *suffix]))
                self.medians = data[self.columns].median()
            data = data[self.columns].fillna(self.medians).to_numpy(dtype=float)
            if fit:
                self.numeric.fit(data)
                self.mean_ = self.numeric.mean_
            encoded.insert(0, self.numeric.transform(data))
        if not encoded:
            raise ValueError("Все признаки пустые или постоянные: " + ", ".join(self.dropped))
        return np.hstack(encoded) if len(encoded) > 1 else encoded[0]

    def transform(self, rows, check=True):
        if "features" not in rows.attrs:
            rows = configured(rows)
        if check:
            if rows.attrs["features"] != self.features or rows.attrs["cycles"] != self.cycles:
                raise ValueError("Изменилась схема признаков. Требуется переобучение.")
            for c, role in self.features.items():
                if rows.attrs["raw"][c] != self.names[c] or (
                    rows[c].notna().any() and kind(rows[c], role) != self.kinds[c]
                ):
                    raise ValueError(
                        f"{self.names[c]} — изменился тип или смысл. Требуется переобучение."
                    )
        return self._convert(rows, False)
