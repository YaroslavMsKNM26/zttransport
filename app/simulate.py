"""Імітаційна модель транспортних потоків Житомира — джерело даних з еталонною розміткою.

Генерує для заданої кількості днів:
  * розклад громадського транспорту (у форматі GTFS);
  * GPS-треки тролейбусів і автобусів (AVL) з шумом, викидами та пропусками;
  * дані детекторів транспорту: середня швидкість і інтенсивність на ланках кожні 5 хв;
  * поїздки таксі (звідки, куди, час, відстань, вартість);
  * еталон: справжні координати, справжні моменти прибуття на зупинки, справжні затори.
"""
from __future__ import annotations

import csv
import io
import math
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from app.city import CITY, City
from app.config import settings
from app.geo import to_latlon
from app.routing import city_graph, dijkstra, path_edges

BIN = 300                      # 5 хв
NBINS = 24 * 3600 // BIN
START_DATE = date(2026, 11, 16)  # понеділок — фіксований календар для відтворюваних експериментів
_CAL = {"start": START_DATE}      # поточний календар (змінюється set_calendar)


def set_calendar(start: date) -> None:
    """Задає дату першого змодельованого дня (наприклад, щоб останній день був сьогоднішнім)."""
    _CAL["start"] = start


def calendar_ending(end: date, days: int) -> date:
    return end - timedelta(days=days - 1)
BUS_FACTOR = 0.75              # частка швидкості потоку, з якою рухається тролейбус/автобус
SCHED_FACTOR = 0.75 * 0.82     # швидкість, закладена в розклад
SCHED_DWELL = 25.0


def day_date(d: int) -> date:
    return _CAL["start"] + timedelta(days=d)


def is_weekend(d: int) -> bool:
    return day_date(d).weekday() >= 5


def congestion_profile(hours: np.ndarray, weekend: bool) -> np.ndarray:
    """Добовий профіль відносної швидкості (1 — вільний рух) з ранковим і вечірнім піками."""
    a_m, a_e, a_d = (0.12, 0.25, 0.10) if weekend else (0.45, 0.50, 0.12)
    return (1 - a_m * np.exp(-((hours - 8.25) / 1.0) ** 2) - a_e * np.exp(-((hours - 17.75) / 1.2) ** 2)
            - a_d * np.exp(-((hours - 13.0) / 1.6) ** 2))


@dataclass
class SimData:
    days: int
    factors: np.ndarray        # (D, E, NBINS) — відносна швидкість потоку
    jams: pd.DataFrame          # day, edge, start, end, severity
    trips: pd.DataFrame         # trip_id, route_id, line, day, vehicle, sched_dep
    stop_times: pd.DataFrame    # trip_id, seq, stop, s, sched_arr, true_arr
    gps: pd.DataFrame           # trip_id, vehicle, route_id, day, t, lat, lon, true_lat, true_lon, is_outlier
    sensors: pd.DataFrame       # edge, day, bin, speed_kmh, count
    taxi: pd.DataFrame          # trip_id, day, t_start, t_end, origin, dest, zone_o, zone_d, distance_m, fare


class Simulator:
    def __init__(self, city: City = CITY, seed: int = settings.seed, gps_noise: float = settings.gps_noise_m,
                 outlier_p: float = settings.gps_outlier_p, dropout_p: float = settings.gps_dropout_p,
                 gps_period: float = settings.gps_period_s):
        self.city = city
        self.rng = np.random.default_rng(seed)
        self.gps_noise, self.outlier_p, self.dropout_p, self.gps_period = gps_noise, outlier_p, dropout_p, gps_period

    # ---- стан дорожньої мережі ----------------------------------------------------
    def _factors(self, days: int):
        E = len(self.city.edges)
        hours = (np.arange(NBINS) + 0.5) * BIN / 3600
        F = np.zeros((days, E, NBINS))
        jams = []
        sens = np.array([self.rng.uniform(1.0, 1.25) if e.magistral else self.rng.uniform(0.7, 1.0)
                         for e in self.city.edges])
        for d in range(days):
            prof = congestion_profile(hours, is_weekend(d))
            # AR(1)-шум для кожної ланки
            eps = np.zeros((E, NBINS))
            z = self.rng.normal(0, 0.035, size=(E, NBINS))
            for b in range(1, NBINS):
                eps[:, b] = 0.8 * eps[:, b - 1] + z[:, b]
            F[d] = np.clip(prof[None, :] ** sens[:, None] * (1 + eps), 0.15, 1.05)
            # випадкові затори (ДТП, ремонт, перекриття)
            n_jams = self.rng.poisson(3 if is_weekend(d) else 6)
            weights = np.array([2.0 if e.magistral else 1.0 for e in self.city.edges])
            for _ in range(n_jams):
                e = int(self.rng.choice(E, p=weights / weights.sum()))
                start = float(self.rng.uniform(7 * 3600, 20 * 3600))
                dur = float(self.rng.uniform(20, 70) * 60)
                sev = float(self.rng.uniform(0.2, 0.5))
                b0, b1 = int(start // BIN), int(math.ceil((start + dur) / BIN))
                F[d, e, b0:b1] = np.minimum(F[d, e, b0:b1], sev * (1 + self.rng.normal(0, 0.05, b1 - b0)))
                jams.append({"day": d, "edge": e, "start": start, "end": start + dur, "severity": sev})
        return F, pd.DataFrame(jams, columns=["day", "edge", "start", "end", "severity"])

    # ---- громадський транспорт ---------------------------------------------------
    def _departures(self, route) -> list[float]:
        t, out = 6 * 3600.0, []
        while t <= 22.5 * 3600:
            out.append(t)
            h = t / 3600
            peak = 7 <= h < 10 or 16 <= h < 19
            t += (route.headway_peak if peak else route.headway_off) * 60
        return out

    def _transit(self, days: int, F: np.ndarray):
        rng, city = self.rng, self.city
        trips, stimes, gps_parts = [], [], []
        for d in range(days):
            for rid, r in city.routes.items():
                seg_len = np.diff(r.stop_s)
                sched_seg = np.array([seg_len[i] / (city.edges[e].vff * SCHED_FACTOR) for i, e in enumerate(r.edges)])
                for k, dep in enumerate(self._departures(r)):
                    trip_id = f"{rid}-{d}-{k:03d}"
                    vehicle = f"{r.line}-{k % 12 + 1:02d}{'a' if r.route_id.endswith('>') else 'b'}"
                    sched = dep + np.concatenate([[0], np.cumsum(sched_seg + SCHED_DWELL)])
                    trips.append((trip_id, rid, r.line, d, vehicle, dep))
                    # фактичний рух
                    t = dep + float(np.clip(rng.normal(30, 60), -60, 300))
                    tl_t, tl_s, true_arr = [], [], []
                    n = len(r.stops)
                    for i in range(n):
                        true_arr.append(t)
                        tl_t.append(t)
                        tl_s.append(r.stop_s[i])
                        if i == n - 1:
                            break
                        h = t / 3600
                        peak = 7 <= h < 10 or 16 <= h < 19
                        dwell = 0.0 if i == 0 else 12 + rng.exponential(22 if peak else 12)
                        t += dwell
                        tl_t.append(t)
                        tl_s.append(r.stop_s[i])
                        e = r.edges[i]
                        b = min(int(t // BIN), NBINS - 1)
                        v = city.edges[e].vff * F[d, e, b] * BUS_FACTOR * rng.uniform(0.92, 1.08)
                        t += seg_len[i] / v
                    tl_t.append(t + rng.uniform(60, 180))   # відстій на кінцевій зупинці
                    tl_s.append(r.stop_s[-1])
                    for i, s in enumerate(r.stops):
                        stimes.append((trip_id, i, s, float(r.stop_s[i]), float(sched[i]), float(true_arr[i])))
                    gps_parts.append(self._pings(trip_id, vehicle, rid, d, r, np.array(tl_t), np.array(tl_s)))
        trips_df = pd.DataFrame(trips, columns=["trip_id", "route_id", "line", "day", "vehicle", "sched_dep"])
        st_df = pd.DataFrame(stimes, columns=["trip_id", "seq", "stop", "s", "sched_arr", "true_arr"])
        return trips_df, st_df, pd.concat(gps_parts, ignore_index=True)

    def _pings(self, trip_id, vehicle, rid, d, r, tl_t, tl_s) -> pd.DataFrame:
        rng = self.rng
        n = int((tl_t[-1] - tl_t[0]) / self.gps_period) + 1
        t = tl_t[0] + np.arange(n) * self.gps_period + rng.uniform(-3, 3, n)
        t = np.unique(np.round(np.clip(t, tl_t[0], tl_t[-1]), 1))
        n = len(t)
        s = np.interp(t, tl_t, tl_s)
        tx, ty = r.poly.point_at(s)
        x = tx + rng.normal(0, self.gps_noise, n)
        y = ty + rng.normal(0, self.gps_noise, n)
        out = rng.random(n) < self.outlier_p
        ang = rng.uniform(0, 2 * np.pi, n)
        dist = rng.uniform(250, 900, n)
        x[out] += dist[out] * np.cos(ang[out])
        y[out] += dist[out] * np.sin(ang[out])
        keep = rng.random(n) >= self.dropout_p
        lat, lon = to_latlon(x, y)
        tlat, tlon = to_latlon(tx, ty)
        return pd.DataFrame({"trip_id": trip_id, "vehicle": vehicle, "route_id": rid, "day": d, "t": np.round(t, 1),
                             "lat": np.round(lat, 6), "lon": np.round(lon, 6),
                             "true_lat": np.round(tlat, 6), "true_lon": np.round(tlon, 6),
                             "is_outlier": out.astype(int)})[keep]

    # ---- детектори транспорту -------------------------------------------------------
    def _sensors(self, days: int, F: np.ndarray, jams: pd.DataFrame) -> pd.DataFrame:
        rng, E = self.rng, len(self.city.edges)
        hours = (np.arange(NBINS) + 0.5) * BIN / 3600
        rows = []
        vff = np.array([e.vff for e in self.city.edges]) * 3.6
        base = np.array([140 if e.magistral else 60 for e in self.city.edges])
        for d in range(days):
            demand = 0.15 + 0.85 * (1 - congestion_profile(hours, is_weekend(d))) / 0.42 * 0.8 + \
                0.35 * np.exp(-((hours - 13) / 5) ** 2)
            speed = np.clip(vff[:, None] * F[d] + rng.normal(0, 2.0, (E, NBINS)), 3, None)
            cnt = rng.poisson(np.clip(base[:, None] * demand[None, :] * np.where(F[d] < 0.45, 0.6, 1.0), 0.5, None))
            for e in range(E):
                rows.append(pd.DataFrame({"edge": e, "day": d, "bin": np.arange(NBINS),
                                          "speed_kmh": np.round(speed[e], 1), "count": cnt[e]}))
        return pd.concat(rows, ignore_index=True)

    # ---- таксі --------------------------------------------------------------------------
    def _taxi(self, days: int, F: np.ndarray, per_day: int) -> pd.DataFrame:
        rng, city = self.rng, self.city
        zones = list(city.zones)
        base_w = {"Центр": 3.0, "Вокзал": 2.0, "Київська": 1.4, "Богунія": 1.3, "Польова": 1.1,
                  "Мальованка": 0.9, "Корбутівка": 1.0, "Крошня": 0.7, "Південний схід": 0.8}
        adj_ff = city_graph(city)
        hours = np.arange(24)
        rows, k = [], 0
        for d in range(days):
            hw = 0.2 + np.exp(-((hours - 8.5) / 1.5) ** 2) + 1.3 * np.exp(-((hours - 18.5) / 2.0) ** 2) + \
                0.6 * np.exp(-((hours - 13) / 3) ** 2) + (0.8 * np.exp(-((hours - 23) / 2) ** 2) if is_weekend(d) else 0)
            hw = hw / hw.sum()
            for _ in range(per_day):
                h = int(rng.choice(24, p=hw))
                t0 = h * 3600 + float(rng.uniform(0, 3600))
                # уранці — з периферії до центру, увечері — навпаки
                w = np.array([base_w[z] for z in zones])
                zo = zones[int(rng.choice(len(zones), p=w / w.sum()))]
                zd = zo
                while zd == zo:
                    zd = zones[int(rng.choice(len(zones), p=w / w.sum()))]
                o, de = str(rng.choice(city.zones[zo])), str(rng.choice(city.zones[zd]))
                if o == de:
                    continue
                res = dijkstra(adj_ff, o, de)
                t, dist = t0, 0.0
                for e in path_edges(city, res.path):
                    b = min(int(t // BIN), NBINS - 1)
                    edge = city.edges[e]
                    t += edge.length / (edge.vff * F[d, e, b] * rng.uniform(0.9, 1.05))
                    dist += edge.length
                t += rng.uniform(30, 120)            # посадка/висадка
                fare = round(45 + 14 * dist / 1000 * (1.3 if 7 <= h < 10 or 17 <= h < 20 else 1.0), 0)
                rows.append((f"X{d}-{k:05d}", d, round(t0, 1), round(t, 1), o, de, zo, zd, round(dist), fare))
                k += 1
        return pd.DataFrame(rows, columns=["trip_id", "day", "t_start", "t_end", "origin", "dest", "zone_o", "zone_d",
                                           "distance_m", "fare"])

    def run(self, days: int = settings.days, taxi_per_day: int = settings.taxi_per_day) -> SimData:
        F, jams = self._factors(days)
        trips, st, gps = self._transit(days, F)
        sensors = self._sensors(days, F, jams)
        taxi = self._taxi(days, F, taxi_per_day)
        return SimData(days, F, jams, trips, st, gps, sensors, taxi)


# ---- експорт розкладу у форматі GTFS ------------------------------------------------------
def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def export_gtfs(trips: pd.DataFrame, stop_times: pd.DataFrame, days: int, city: City = CITY, day: int = 0) -> bytes:
    """Формує ZIP-архів GTFS Static (agency, stops, routes, trips, stop_times, shapes, calendar)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def write(name, header, rows):
            s = io.StringIO()
            w = csv.writer(s)
            w.writerow(header)
            w.writerows(rows)
            z.writestr(name, s.getvalue())
        write("agency.txt", ["agency_id", "agency_name", "agency_url", "agency_timezone", "agency_lang"],
              [["ZT", "Житомирський громадський транспорт (модель)", "https://zt-rada.gov.ua", "Europe/Kyiv", "uk"]])
        write("stops.txt", ["stop_id", "stop_name", "stop_lat", "stop_lon", "zone_id"],
              [[n["id"], n["name"], n["lat"], n["lon"], n["zone"]] for n in city.nodes.values()])
        lines = {r.line: r for r in city.routes.values()}
        write("routes.txt", ["route_id", "agency_id", "route_short_name", "route_long_name", "route_type", "route_color"],
              [[l, "ZT", l, r.name.split(" (")[0], 800 if r.kind == "trolleybus" else 3, r.color.lstrip("#")]
               for l, r in lines.items()])
        write("calendar.txt", ["service_id", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
                               "sunday", "start_date", "end_date"],
              [["ALL", 1, 1, 1, 1, 1, 1, 1, day_date(0).strftime("%Y%m%d"), day_date(days - 1).strftime("%Y%m%d")]])
        tr = trips[trips.day == day]
        write("trips.txt", ["route_id", "service_id", "trip_id", "direction_id", "shape_id"],
              [[row.line, "ALL", row.trip_id, 0 if row.route_id.endswith(">") else 1, row.route_id]
               for row in tr.itertuples()])
        st = stop_times[stop_times.trip_id.isin(tr.trip_id)]
        write("stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "shape_dist_traveled"],
              [[row.trip_id, _hms(row.sched_arr), _hms(row.sched_arr + (0 if row.seq == 0 else SCHED_DWELL)),
                row.stop, row.seq + 1, round(row.s)] for row in st.itertuples()])
        shapes = []
        for rid, r in city.routes.items():
            lat, lon = to_latlon(r.poly.x, r.poly.y)
            shapes += [[rid, round(float(a), 6), round(float(b), 6), i + 1, round(float(s))]
                       for i, (a, b, s) in enumerate(zip(lat, lon, r.poly.s))]
        write("shapes.txt", ["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence", "shape_dist_traveled"], shapes)
    return buf.getvalue()
