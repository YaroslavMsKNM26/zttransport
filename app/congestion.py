"""Виявлення заторів (аномального зниження швидкості) за даними детекторів транспорту.

Методи:
  * rule    — порогове правило: v / v_вільна < θ (θ = 0,5);
  * zscore  — робастна z-оцінка відносно «звичайної» швидкості для цієї ланки й часу доби:
              z = (v − медіана) / (1,4826 · MAD); затор, якщо z < −3;
  * iforest — Isolation Forest на ознаках: v/v_вільна, v/медіана, зміна швидкості, z-оцінка, інтенсивність;
  * combined — запропонований комбінований метод: затор, якщо одночасно z < −3 (аномально для цього часу)
              і v / v_вільна < 0,7 (рух справді повільний) — відсікає нічні «аномалії» на вільних дорогах.
Базові профілі (медіана, MAD) обчислюються на навчальних днях окремо для будніх і вихідних.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.city import CITY, City
from app.config import settings
from app.simulate import BIN, NBINS, is_weekend

METHODS = ("rule", "zscore", "iforest", "combined")
COMBINED_RATIO = 0.7


def label_bins(sensors: pd.DataFrame, jams: pd.DataFrame) -> np.ndarray:
    """Еталонна мітка інтервалу: затор діє більше половини 5-хвилинного інтервалу."""
    y = np.zeros(len(sensors), int)
    key = {(d, e, b): i for i, (d, e, b) in enumerate(zip(sensors.day.values, sensors.edge.values, sensors["bin"].values))}
    for j in jams.itertuples():
        for b in range(int(j.start // BIN), int(np.ceil(j.end / BIN))):
            overlap = min(j.end, (b + 1) * BIN) - max(j.start, b * BIN)
            i = key.get((j.day, j.edge, b))
            if i is not None and overlap >= BIN / 2:
                y[i] = 1
    return y


class CongestionDetector:
    def __init__(self, city: City = CITY, ratio_thr: float = settings.jam_ratio, z_thr: float = settings.jam_z,
                 window: int = 2):
        self.city, self.ratio_thr, self.z_thr, self.window = city, ratio_thr, z_thr, window
        self.vff = np.array([e.vff * 3.6 for e in city.edges])

    def fit(self, sensors: pd.DataFrame):
        """Профілі медіани та MAD для (тип дня, ланка, інтервал) з урахуванням сусідніх інтервалів (±window)."""
        E = len(self.city.edges)
        self.med = np.zeros((2, E, NBINS))
        self.mad = np.zeros((2, E, NBINS))
        for wk in (0, 1):
            days = sorted(d for d in sensors.day.unique() if is_weekend(int(d)) == bool(wk))
            if not days:
                days = sorted(sensors.day.unique())
            sub = sensors[sensors.day.isin(days)]
            V = np.full((len(days), E, NBINS), np.nan)
            di = {d: k for k, d in enumerate(days)}
            V[[di[d] for d in sub.day.values], sub.edge.values, sub["bin"].values] = sub.speed_kmh.values
            stack = np.concatenate([np.roll(V, sh, axis=2) for sh in range(-self.window, self.window + 1)], axis=0)
            med = np.nanmedian(stack, axis=0)
            mad = np.nanmedian(np.abs(stack - med[None]), axis=0)
            self.med[wk], self.mad[wk] = med, np.maximum(mad, 1.5)
        F = self._features(sensors)
        self.iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(F)
        return self

    def _base(self, sensors: pd.DataFrame):
        wk = np.array([int(is_weekend(int(d))) for d in sensors.day.values])
        e, b = sensors.edge.values, sensors["bin"].values
        return self.med[wk, e, b], self.mad[wk, e, b]

    def _features(self, sensors: pd.DataFrame) -> np.ndarray:
        med, mad = self._base(sensors)
        v = sensors.speed_kmh.values
        z = (v - med) / (1.4826 * mad)
        prev = sensors.groupby(["day", "edge"]).speed_kmh.shift(1).fillna(sensors.speed_kmh).values
        cnt = sensors["count"].values
        cnt_ratio = cnt / np.maximum(sensors.groupby(["edge", "bin"])["count"].transform("median").values, 1)
        return np.column_stack([v / self.vff[sensors.edge.values], v / np.maximum(med, 1), (v - prev) / np.maximum(med, 1),
                                np.clip(z, -20, 20), cnt_ratio])

    def scores(self, sensors: pd.DataFrame, method: str) -> np.ndarray:
        """Оцінка «заторності»: більше значення — сильніша аномалія."""
        v = sensors.speed_kmh.values
        if method == "rule":
            return self.ratio_thr - v / self.vff[sensors.edge.values]
        med, mad = self._base(sensors)
        z = (v - med) / (1.4826 * mad)
        if method == "zscore":
            return self.z_thr - z
        if method == "combined":
            return np.minimum(self.z_thr - z, COMBINED_RATIO - v / self.vff[sensors.edge.values])
        if method == "iforest":
            F = self._features(sensors)
            s = -self.iforest.decision_function(F)
            return np.where(z < -1.5, s, -1.0)    # цікавить лише помітне зниження швидкості
        raise ValueError(method)

    def predict(self, sensors: pd.DataFrame, method: str, persist: int = 2) -> np.ndarray:
        """Бінарне рішення; persist — мінімальна тривалість (у 5-хв інтервалах) для підтвердження затору."""
        p = (self.scores(sensors, method) > 0).astype(int)
        return persistence(sensors, p, persist) if persist > 1 else p


def persistence(sensors: pd.DataFrame, p: np.ndarray, k: int) -> np.ndarray:
    """Залишає лише серії з ≥ k послідовних позначених інтервалів однієї ланки."""
    df = pd.DataFrame({"g": sensors.day.values * 10_000 + sensors.edge.values, "b": sensors["bin"].values, "p": p})
    order = np.lexsort((df.b.values, df.g.values))
    g, pv = df.g.values[order], df.p.values[order]
    run_id = np.cumsum(np.r_[1, (pv[1:] != pv[:-1]) | (g[1:] != g[:-1])])
    run_len = np.bincount(run_id)[run_id]
    keep = (pv == 1) & (run_len >= k)
    out = np.zeros(len(p), int)
    out[order] = keep
    return out


def to_events(sensors: pd.DataFrame, pred: np.ndarray, min_bins: int = 1) -> pd.DataFrame:
    """Об'єднання сусідніх позначених інтервалів однієї ланки в події заторів."""
    df = sensors[["day", "edge", "bin", "speed_kmh"]].assign(p=pred)
    df = df[df.p == 1].sort_values(["day", "edge", "bin"])
    events = []
    for (d, e), g in df.groupby(["day", "edge"]):
        bins = g["bin"].values
        start = bins[0]
        prev = bins[0]
        sp = [g.speed_kmh.values[0]]
        for b, v in zip(bins[1:], g.speed_kmh.values[1:]):
            if b == prev + 1:
                prev = b
                sp.append(v)
                continue
            if prev - start + 1 >= min_bins:
                events.append((int(d), int(e), int(start) * BIN, int(prev + 1) * BIN, float(np.mean(sp))))
            start = prev = b
            sp = [v]
        if prev - start + 1 >= min_bins:
            events.append((int(d), int(e), int(start) * BIN, int(prev + 1) * BIN, float(np.mean(sp))))
    return pd.DataFrame(events, columns=["day", "edge", "start", "end", "mean_speed"])


def event_metrics(jams: pd.DataFrame, events: pd.DataFrame) -> dict:
    """Повнота на рівні подій і середня затримка виявлення (хв)."""
    found, delays = 0, []
    for j in jams.itertuples():
        ev = events[(events.day == j.day) & (events.edge == j.edge) & (events.end > j.start) & (events.start < j.end)]
        if len(ev):
            found += 1
            delays.append(max(ev.start.min() - j.start, 0) / 60)
    false_events = 0
    for ev in events.itertuples():
        jj = jams[(jams.day == ev.day) & (jams.edge == ev.edge) & (jams.end > ev.start) & (jams.start < ev.end)]
        false_events += int(len(jj) == 0)
    return {"event_recall": found / max(len(jams), 1), "detect_delay_min": float(np.mean(delays)) if delays else float("nan"),
            "false_events": false_events, "events": len(events)}
