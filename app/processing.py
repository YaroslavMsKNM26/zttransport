"""Обробка AVL-даних: прив'язка до маршруту (map-matching), моменти прибуття на зупинки, затримки.

Для кожного рейсу:
  1. очищені координати проєктуються на полілінію маршруту → пройдена відстань s(t);
  2. s(t) робиться неспадною (транспортний засіб не рухається назад по маршруту);
  3. момент прибуття на зупинку j — лінійна інтерполяція часу перетину відмітки s_j;
  4. затримка = фактичний момент прибуття − плановий за розкладом.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.city import CITY, City
from app.cleaning import clean_track
from app.geo import to_xy

MAX_OFFROUTE = 120.0   # м — точки далі від маршруту не використовуються для прив'язки


def match_trip(route, t, x, y):
    """Повертає (t, s_monotonic) для точок, що прив'язані до маршруту."""
    s, d = route.poly.project(x, y)
    ok = d <= MAX_OFFROUTE
    t, s = t[ok], s[ok]
    if len(s) == 0:
        return t, s
    return t, np.maximum.accumulate(s)


def arrivals(stop_s, t, s, tol: float = 15.0):
    """Оцінки моментів прибуття на зупинки (NaN, якщо зупинка не покрита даними)."""
    out = np.full(len(stop_s), np.nan)
    if len(t) < 2:
        return out
    for j, sj in enumerate(stop_s):
        target = max(sj - tol, 0.0) if j else 0.0
        if j == 0:
            out[j] = t[0] if s[0] <= sj + 60 else np.nan
            continue
        idx = np.searchsorted(s, target, side="left")
        if idx == 0 or idx >= len(s):
            continue
        s0, s1, t0, t1 = s[idx - 1], s[idx], t[idx - 1], t[idx]
        if t1 - t0 > 180:        # завеликий пропуск даних
            continue
        out[j] = t0 + (target - s0) / max(s1 - s0, 1e-6) * (t1 - t0) if s1 > s0 else t1
    return out


def process_trips(gps: pd.DataFrame, stop_times: pd.DataFrame, trips: pd.DataFrame, method: str = "kalman",
                  city: City = CITY):
    """Очищення + прив'язка + прибуття для всіх рейсів.

    Повертає (clean_gps, track, arrivals_df): clean_gps — очищені координати; track — пройдена
    відстань s(t) уздовж маршруту; arrivals_df — stop_times з колонками est_arr і delay.
    """
    route_of = dict(zip(trips.trip_id, trips.route_id))
    clean_parts, arr_rows, track_parts = [], [], []
    st_groups = {k: g for k, g in stop_times.groupby("trip_id", sort=False)}
    for trip_id, g in gps.groupby("trip_id", sort=False):
        g = g.sort_values("t")
        r = city.routes[route_of[trip_id]]
        x, y = to_xy(g.lat.values, g.lon.values)
        tc, xc, yc, rej = clean_track(g.t.values, x, y, method)
        tm, sm = match_trip(r, tc, xc, yc)
        st = st_groups[trip_id]
        est = arrivals(r.stop_s, tm, sm)
        arr_rows.append(pd.DataFrame({"trip_id": trip_id, "seq": np.arange(len(est)), "est_arr": est}))
        clean_parts.append(pd.DataFrame({"trip_id": trip_id, "t": tc, "x": xc, "y": yc}))
        track_parts.append(pd.DataFrame({"trip_id": trip_id, "t": tm, "s": sm}))
    arr = stop_times.merge(pd.concat(arr_rows, ignore_index=True), on=["trip_id", "seq"], how="left")
    arr["delay"] = arr.est_arr - arr.sched_arr
    return pd.concat(clean_parts, ignore_index=True), pd.concat(track_parts, ignore_index=True), arr
