"""Аналітика поїздок таксі та оцінювання тривалості поїздки за маршрутом на графі вулиць.

Тривалість поїздки оцінюється як час проїзду найшвидшого шляху (A*), де швидкості ланок беруться:
  * free      — швидкість вільного руху (статична карта);
  * profile   — історичний профіль: медіанна швидкість ланки для цього інтервалу доби (навчальні дні);
  * realtime  — поточна швидкість від детекторів у момент замовлення.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.city import CITY, City
from app.routing import astar, city_graph, city_heuristic, path_edges
from app.simulate import BIN, NBINS, is_weekend

PICKUP_S = 75.0
METHODS = ("free", "profile", "realtime")


def demand_stats(taxi: pd.DataFrame) -> dict:
    t = taxi.assign(hour=(taxi.t_start // 3600).astype(int), dur_min=(taxi.t_end - taxi.t_start) / 60,
                    km=taxi.distance_m / 1000)
    return {
        "by_hour": t.groupby("hour").size().reindex(range(24), fill_value=0).tolist(),
        "by_zone": t.groupby("zone_o").size().sort_values(ascending=False).to_dict(),
        "od": t.groupby(["zone_o", "zone_d"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "trips": int(len(t)), "avg_km": round(float(t.km.mean()), 2), "avg_min": round(float(t.dur_min.mean()), 1),
        "avg_fare": round(float(t.fare.mean()), 1), "revenue": float(t.fare.sum()),
        "avg_speed_kmh": round(float((t.km / (t.dur_min / 60)).mean()), 1),
    }


class TravelTimeEstimator:
    def __init__(self, city: City = CITY):
        self.city = city
        self.vff = np.array([e.vff for e in city.edges])
        self.vmax = float(self.vff.max() * 1.05)

    def fit(self, sensors: pd.DataFrame):
        E = len(self.city.edges)
        self.profile = np.zeros((2, E, NBINS))
        for wk in (0, 1):
            sub = sensors[[is_weekend(int(d)) == bool(wk) for d in sensors.day.values]]
            if len(sub) == 0:
                sub = sensors
            med = sub.groupby(["edge", "bin"]).speed_kmh.median()
            arr = np.tile(self.vff[:, None] * 3.6, (1, NBINS))
            arr[med.index.get_level_values(0), med.index.get_level_values(1)] = med.values
            self.profile[wk] = arr / 3.6
        return self

    def speeds(self, method: str, day: int, t: float, live: np.ndarray | None = None) -> np.ndarray:
        b = min(int(t // BIN), NBINS - 1)
        if method == "free":
            return self.vff
        if method == "profile":
            return self.profile[int(is_weekend(day)), :, b]
        if method == "realtime":
            return live[day, :, b] / 3.6
        raise ValueError(method)

    def estimate(self, origin: str, dest: str, method: str, day: int, t: float, live=None):
        v = self.speeds(method, day, t, live)
        adj = city_graph(self.city, lambda i: v[i])
        res = astar(adj, origin, dest, city_heuristic(self.city, dest, self.vmax))
        return res.cost + PICKUP_S, res


def live_speed_table(sensors: pd.DataFrame, city: City = CITY) -> np.ndarray:
    D, E = int(sensors.day.max()) + 1, len(city.edges)
    out = np.tile(np.array([e.vff * 3.6 for e in city.edges])[None, :, None], (D, 1, NBINS))
    out[sensors.day.values, sensors.edge.values, sensors["bin"].values] = sensors.speed_kmh.values
    return out
