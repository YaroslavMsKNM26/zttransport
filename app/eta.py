"""Прогнозування часу прибуття громадського транспорту на зупинку (ETA).

Порівнюються методи:
  * schedule  — за розкладом: t_приб = t_план(зупинка);
  * historical — історичне середнє: сума середніх часів проїзду перегонів для маршруту й години;
  * ridge     — лінійна регресія з L2-регуляризацією;
  * gboost    — градієнтний бустинг дерев рішень (HistGradientBoostingRegressor).
Ознаки поєднують дані трьох джерел: GPS-трек транспортного засобу, розклад і детектори транспорту.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from app.city import CITY, City
from app.simulate import BIN, NBINS, is_weekend

NUM_FEATURES = ["rem_dist", "n_stops", "hour_sin", "hour_cos", "weekend", "cur_delay", "veh_speed",
                "sched_rem", "net_ratio"]
CAT_FEATURES = ["route_id"]
METHODS = ("schedule", "historical", "ridge", "gboost")


def sensor_ratio_table(sensors: pd.DataFrame, city: City = CITY) -> np.ndarray:
    """Масив (D, E, NBINS) відношення виміряної швидкості до швидкості вільного руху."""
    D = int(sensors.day.max()) + 1
    E = len(city.edges)
    out = np.ones((D, E, NBINS))
    vff = np.array([e.vff * 3.6 for e in city.edges])
    out[sensors.day.values, sensors.edge.values, sensors["bin"].values] = sensors.speed_kmh.values / vff[sensors.edge.values]
    return np.clip(out, 0.05, 1.2)


def build_samples(track: pd.DataFrame, arr: pd.DataFrame, trips: pd.DataFrame, ratio: np.ndarray,
                  step: float = 120.0, horizon: int = 8, city: City = CITY, at: float | None = None) -> pd.DataFrame:
    """Навчальні/тестові приклади. at — режим запиту: ознаки в момент at для всіх наступних зупинок."""
    meta = trips.set_index("trip_id")
    tr_groups = {k: g for k, g in track.groupby("trip_id", sort=False)}
    rows = []
    for trip_id, a in arr.groupby("trip_id", sort=False):
        g = tr_groups.get(trip_id)
        if g is None or len(g) < (2 if at is not None else 5):
            continue
        a = a.sort_values("seq")
        rid, day = meta.at[trip_id, "route_id"], int(meta.at[trip_id, "day"])
        r = city.routes[rid]
        t, s = g.t.values, g.s.values
        stop_s, sched, est, true = r.stop_s, a.sched_arr.values, a.est_arr.values, a.true_arr.values
        n = len(stop_s)
        moments = [at] if at is not None else np.arange(t[0] + 60, t[-1], step)
        for tq in moments:
            if tq < t[0]:
                continue
            i = np.searchsorted(t, tq, side="right") - 1
            s_now = s[i]
            j0 = int(np.searchsorted(stop_s, s_now + 15, side="right") - 1)
            if j0 >= n - 1 or np.isnan(est[j0]):
                continue
            i5 = np.searchsorted(t, tq - 300, side="left")
            veh_speed = (s_now - s[i5]) / max(t[i] - t[i5], 1.0)
            sched_now = np.interp(s_now, stop_s, sched)
            b = min(int(tq // BIN), NBINS - 1)
            h = tq / 3600
            for j in range(j0 + 1, n if at is not None else min(j0 + 1 + horizon, n)):
                if at is None and (est[j] <= tq or np.isnan(est[j])):
                    continue
                net = float(ratio[day, r.edges[j0:j], b].mean())
                rows.append((trip_id, rid, day, tq, j0, j, stop_s[j] - s_now, j - j0, np.sin(2 * np.pi * h / 24),
                             np.cos(2 * np.pi * h / 24), float(is_weekend(day)), est[j0] - sched[j0], veh_speed,
                             sched[j] - sched_now, net, sched[j] - tq, (s_now - stop_s[j0]), est[j] - tq, true[j] - tq))
    cols = ["trip_id", "route_id", "day", "tq", "j0", "j", "rem_dist", "n_stops", "hour_sin", "hour_cos", "weekend",
            "cur_delay", "veh_speed", "sched_rem", "net_ratio", "sched_eta", "s_from_last", "y_est", "y_true"]
    return pd.DataFrame(rows, columns=cols)


class HistoricalETA:
    """Середній час проїзду перегону (маршрут, номер перегону, година)."""

    def fit(self, arr: pd.DataFrame, trips: pd.DataFrame):
        a = arr.merge(trips[["trip_id", "route_id"]], on="trip_id").sort_values(["trip_id", "seq"])
        a["tt"] = a.groupby("trip_id").est_arr.shift(-1) - a.est_arr
        a["hour"] = (a.est_arr // 3600).clip(0, 23)
        a = a.dropna(subset=["tt"])
        self.tab = a.groupby(["route_id", "seq", "hour"]).tt.mean().to_dict()
        self.seg = a.groupby(["route_id", "seq"]).tt.mean().to_dict()
        return self

    def _tt(self, rid, k, hour):
        return self.tab.get((rid, k, hour), self.seg.get((rid, k), 120.0))

    def predict(self, X: pd.DataFrame, city: City = CITY) -> np.ndarray:
        out = np.empty(len(X))
        for idx, row in enumerate(X.itertuples(index=False)):
            r = city.routes[row.route_id]
            hour = int(row.tq // 3600)
            seg_len = r.stop_s[row.j0 + 1] - r.stop_s[row.j0]
            frac = min(row.s_from_last / seg_len, 1.0) if seg_len > 0 else 0.0
            total = (1 - frac) * self._tt(row.route_id, row.j0, hour)
            for k in range(row.j0 + 1, row.j):
                total += self._tt(row.route_id, k, hour)
            out[idx] = total
        return out


def make_model(name: str):
    if name == "ridge":
        pre = ColumnTransformer([("num", StandardScaler(), NUM_FEATURES),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])
        return make_pipeline(pre, Ridge(alpha=1.0))
    if name == "gboost":
        pre = ColumnTransformer([("num", "passthrough", NUM_FEATURES),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)])
        return make_pipeline(pre, HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                                                random_state=42))
    raise ValueError(name)


class ETAPredictor:
    """Навчання всіх методів і прогноз."""

    def fit(self, train: pd.DataFrame, arr_train: pd.DataFrame, trips: pd.DataFrame):
        self.hist = HistoricalETA().fit(arr_train, trips)
        self.models = {}
        for m in ("ridge", "gboost"):
            self.models[m] = make_model(m).fit(train[NUM_FEATURES + CAT_FEATURES], train.y_est)
        return self

    def predict(self, X: pd.DataFrame, method: str) -> np.ndarray:
        if method == "schedule":
            return np.maximum(X.sched_eta.values, 0)
        if method == "historical":
            return self.hist.predict(X)
        return np.maximum(self.models[method].predict(X[NUM_FEATURES + CAT_FEATURES]), 0)


def eta_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape": float(np.mean(np.abs(err) / np.maximum(y, 60)) * 100),
            "within60": float(np.mean(np.abs(err) <= 60) * 100), "bias": float(np.mean(err))}
