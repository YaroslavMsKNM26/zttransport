"""Збір даних: валідація та завантаження записів з різних джерел у сховище.

Джерела: AVL/GPS-трекери громадського транспорту, детектори транспорту на ланках
вулично-дорожньої мережі, записи поїздок таксі, розклад GTFS. Кожен пакет даних
перевіряється (обов'язкові поля, типи, допустимі діапазони, межі міста, дублікати),
а результат фіксується в журналі збору (ingest_log).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.storage import Storage

# межі Житомирської міської територіальної громади (з запасом)
BBOX = {"lat": (50.15, 50.36), "lon": (28.50, 28.86)}

SCHEMAS = {
    "gps": {"required": ["vehicle", "route_id", "day", "t", "lat", "lon"],
            "optional": {"trip_id": None, "true_lat": np.nan, "true_lon": np.nan, "is_outlier": 0},
            "table": "gps_raw"},
    "sensors": {"required": ["edge", "day", "bin", "speed_kmh", "count"], "optional": {}, "table": "sensors"},
    "taxi": {"required": ["trip_id", "day", "t_start", "t_end", "origin", "dest", "distance_m", "fare"],
             "optional": {"zone_o": "", "zone_d": ""}, "table": "taxi"},
}


@dataclass
class IngestResult:
    kind: str
    accepted: int
    rejected: int
    ms: float
    errors: dict


def validate(kind: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Повертає (коректні записи, лічильники причин відхилення)."""
    if kind not in SCHEMAS:
        raise ValueError(f"Невідомий тип даних: {kind}")
    sch = SCHEMAS[kind]
    missing = [c for c in sch["required"] if c not in df.columns]
    if missing:
        raise ValueError(f"Відсутні обов'язкові колонки: {', '.join(missing)}")
    df = df.copy()
    for c, v in sch["optional"].items():
        if c not in df.columns:
            df[c] = v
    errors: dict[str, int] = {}
    ok = pd.Series(True, index=df.index)

    def bad(mask, reason):
        nonlocal ok
        mask = mask & ok
        if mask.any():
            errors[reason] = errors.get(reason, 0) + int(mask.sum())
        ok &= ~mask

    num_cols = {"gps": ["day", "t", "lat", "lon"], "sensors": ["edge", "day", "bin", "speed_kmh", "count"],
                "taxi": ["day", "t_start", "t_end", "distance_m", "fare"]}[kind]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad(df[num_cols].isna().any(axis=1), "нечислові або порожні значення")
    if kind == "gps":
        bad(~df.lat.between(*BBOX["lat"]) | ~df.lon.between(*BBOX["lon"]), "координати поза межами міста")
        bad(~df.t.between(0, 86400 * 2), "некоректний час")
        fallback = df.vehicle.astype(str) + "-" + df.day.fillna(-1).astype(int).astype(str)
        df["trip_id"] = df["trip_id"].where(df["trip_id"].notna(), fallback)
        bad(df.duplicated(["vehicle", "day", "t"]), "дублікати")
    elif kind == "sensors":
        bad(~df.speed_kmh.between(0, 150), "швидкість поза діапазоном 0–150 км/год")
        bad(df["count"] < 0, "від'ємна інтенсивність")
        bad(~df["bin"].between(0, 287), "некоректний номер інтервалу")
    elif kind == "taxi":
        bad(df.t_end <= df.t_start, "кінець поїздки раніше за початок")
        bad(df.distance_m <= 0, "нульова відстань")
        dur_h = (df.t_end - df.t_start) / 3600
        bad((df.distance_m / 1000) / dur_h.where(dur_h > 0, np.nan) > 130, "нереальна середня швидкість")
        bad(df.duplicated(["trip_id"]), "дублікати")
    cols = sch["required"] + [c for c in sch["optional"] if c not in sch["required"]]
    return df.loc[ok, cols], errors


def ingest(store: Storage, kind: str, df: pd.DataFrame, source: str) -> IngestResult:
    t0 = time.perf_counter()
    good, errors = validate(kind, df)
    if kind == "gps":
        good = good.assign(source=source)
    store.write_df(SCHEMAS[kind]["table"], good)
    ms = (time.perf_counter() - t0) * 1000
    rejected = len(df) - len(good)
    store.log(source, kind, len(good), rejected, ms, "; ".join(f"{k}: {v}" for k, v in errors.items()))
    return IngestResult(kind, len(good), rejected, ms, errors)
