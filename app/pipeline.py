"""Конвеєр: збір → очищення → обробка → аналітика й моделі → збереження результатів.

Останній змодельований день використовується як тестовий («сьогодні»), попередні — як історія для навчання.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.city import CITY
from app.collect.ingest import ingest
from app.config import settings
from app.congestion import METHODS as JAM_METHODS, CongestionDetector, event_metrics, label_bins, to_events
from app.eta import METHODS as ETA_METHODS, ETAPredictor, build_samples, eta_metrics, sensor_ratio_table
from app.evaluation import cleaning_quality, prf
from app.geo import to_latlon
from app.processing import process_trips
from app.routing import astar, city_graph, city_heuristic, dijkstra
from datetime import date

from app.simulate import Simulator, calendar_ending, day_date, set_calendar
from app.storage import Storage
from app.taxi import METHODS as TAXI_METHODS, TravelTimeEstimator, demand_stats, live_speed_table


@dataclass
class Models:
    days: int
    eta: ETAPredictor
    jam: CongestionDetector
    tte: TravelTimeEstimator
    live: np.ndarray                      # (D, E, NBINS) швидкості детекторів, км/год
    ratio: np.ndarray
    extra: dict = field(default_factory=dict)


def model_path():
    return settings.model_dir / "models.pkl"


def save_models(m: Models) -> None:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_path(), "wb") as fh:
        pickle.dump(m, fh)


def load_models():
    try:
        with open(model_path(), "rb") as fh:
            return pickle.load(fh)
    except Exception:  # noqa: BLE001
        return None


def write_network(store: Storage) -> None:
    store.write_df("stops", pd.DataFrame([{"stop_id": n["id"], "name": n["name"], "lat": n["lat"], "lon": n["lon"],
                                            "zone": n["zone"]} for n in CITY.nodes.values()]), replace=True)
    store.write_df("edges", pd.DataFrame([{"edge": e.idx, "u": e.u, "v": e.v, "length": round(e.length, 1),
                                            "vff_kmh": round(e.vff * 3.6, 1), "magistral": int(e.magistral)}
                                           for e in CITY.edges]), replace=True)
    store.write_df("routes", pd.DataFrame([{"route_id": r.route_id, "line": r.line, "name": r.name, "kind": r.kind,
                                             "color": r.color, "stops": ",".join(r.stops)} for r in CITY.routes.values()]),
                   replace=True)


def run(store: Storage, days: int = settings.days, seed: int = settings.seed, log=print,
        end_date: date | None = None) -> dict:
    """end_date — дата останнього (тестового) дня; за замовчуванням сьогодні."""
    if end_date is None:
        end_date = date.fromisoformat(settings.end_date) if settings.end_date else date.today()
    set_calendar(calendar_ending(end_date, days))
    T = {}
    t0 = time.perf_counter()
    store.reset()
    write_network(store)
    sim = Simulator(seed=seed).run(days=days)
    T["simulate_s"] = time.perf_counter() - t0
    log(f"Симуляція: {len(sim.gps)} GPS-точок, {len(sim.sensors)} записів детекторів, {len(sim.taxi)} поїздок таксі")

    # 1. збір (валідація і запис)
    t1 = time.perf_counter()
    store.write_df("trips", sim.trips)
    ingest(store, "gps", sim.gps, "AVL-трекери (симулятор)")
    ingest(store, "sensors", sim.sensors, "Детектори транспорту (симулятор)")
    ingest(store, "taxi", sim.taxi, "Служби таксі (симулятор)")
    store.write_df("jams_true", sim.jams)
    T["ingest_s"] = time.perf_counter() - t1

    # 2. очищення та обробка AVL
    t1 = time.perf_counter()
    clean, track, arr = process_trips(sim.gps, sim.stop_times, sim.trips, "kalman")
    lat, lon = to_latlon(clean.x.values, clean.y.values)
    store.write_df("gps_clean", pd.DataFrame({"trip_id": clean.trip_id, "t": clean.t.round(1),
                                              "lat": np.round(lat, 6), "lon": np.round(lon, 6)}))
    store.write_df("stop_times", arr[["trip_id", "seq", "stop", "s", "sched_arr", "true_arr", "est_arr", "delay"]])
    T["process_s"] = time.perf_counter() - t1
    test_day = days - 1
    test_trips = sim.trips[sim.trips.day == test_day]
    gps_test = sim.gps[sim.gps.trip_id.isin(test_trips.trip_id)]
    st_test = sim.stop_times[sim.stop_times.trip_id.isin(test_trips.trip_id)]
    t1 = time.perf_counter()
    store.set_metric("cleaning", cleaning_quality(gps_test, st_test, test_trips))
    T["quality_s"] = time.perf_counter() - t1

    # 3. прогноз часу прибуття
    t1 = time.perf_counter()
    ratio = sensor_ratio_table(sim.sensors)
    samples = build_samples(track, arr, sim.trips, ratio)
    train, test = samples[samples.day < test_day], samples[samples.day == test_day]
    arr_train = arr[arr.trip_id.isin(sim.trips[sim.trips.day < test_day].trip_id)]
    eta = ETAPredictor().fit(train, arr_train, sim.trips)
    store.set_metric("eta", {m: eta_metrics(test.y_true.values, eta.predict(test, m)) for m in ETA_METHODS})
    store.set_metric("eta_samples", {"train": int(len(train)), "test": int(len(test))})
    T["eta_s"] = time.perf_counter() - t1

    # 4. затори
    t1 = time.perf_counter()
    jam = CongestionDetector().fit(sim.sensors[sim.sensors.day < test_day])
    y = label_bins(sim.sensors, sim.jams)
    te = (sim.sensors.day == test_day).values
    jam_metrics, ev_rows = {}, []
    for m in JAM_METHODS:
        p = jam.predict(sim.sensors, m)
        ev = to_events(sim.sensors, p)
        jam_metrics[m] = {**prf(y[te], p[te]), **event_metrics(sim.jams[sim.jams.day == test_day], ev[ev.day == test_day])}
        ev_rows.append(ev.assign(method=m))
    store.write_df("jams_detected", pd.concat(ev_rows, ignore_index=True)[["method", "day", "edge", "start", "end", "mean_speed"]])
    store.set_metric("congestion", jam_metrics)
    T["congestion_s"] = time.perf_counter() - t1

    # 5. таксі: тривалість поїздки
    t1 = time.perf_counter()
    tte = TravelTimeEstimator().fit(sim.sensors[sim.sensors.day < test_day])
    live = live_speed_table(sim.sensors)
    tx = sim.taxi[sim.taxi.day == test_day].sample(n=min(400, (sim.taxi.day == test_day).sum()), random_state=1)
    actual = (tx.t_end - tx.t_start).values
    taxi_m = {}
    for m in TAXI_METHODS:
        pred = np.array([tte.estimate(r.origin, r.dest, m, r.day, r.t_start, live)[0] for r in tx.itertuples()])
        err = pred - actual
        taxi_m[m] = {"mae": float(np.abs(err).mean()), "mape": float((np.abs(err) / actual).mean() * 100),
                     "bias": float(err.mean())}
    store.set_metric("taxi_tt", taxi_m)
    store.set_metric("taxi_stats", demand_stats(sim.taxi[sim.taxi.day == test_day]))
    T["taxi_s"] = time.perf_counter() - t1

    # 6. маршрути: порівняння Дейкстри та A* на графі міста
    t1 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nodes = list(CITY.nodes)
    adj = city_graph(CITY)
    vmax = max(e.vff for e in CITY.edges) * 1.05
    rows = []
    for _ in range(300):
        a, b = rng.choice(nodes, 2, replace=False)
        t_d = time.perf_counter(); rd = dijkstra(adj, a, b); t_d = time.perf_counter() - t_d
        t_a = time.perf_counter(); ra = astar(adj, a, b, city_heuristic(CITY, b, vmax)); t_a = time.perf_counter() - t_a
        rows.append((rd.expanded, ra.expanded, t_d * 1e6, t_a * 1e6, abs(rd.cost - ra.cost) < 1e-6))
    r = np.array(rows, dtype=float)
    store.set_metric("routing_city", {"dijkstra_expanded": float(r[:, 0].mean()), "astar_expanded": float(r[:, 1].mean()),
                                      "dijkstra_us": float(r[:, 2].mean()), "astar_us": float(r[:, 3].mean()),
                                      "same_cost": float(r[:, 4].mean())})
    T["routing_s"] = time.perf_counter() - t1

    models = Models(days, eta, jam, tte, live, ratio)
    save_models(models)
    T["total_s"] = time.perf_counter() - t0
    summary = {"days": days, "seed": seed, "test_day": test_day, "start_date": day_date(0).isoformat(), "gps_points": int(len(sim.gps)),
               "trips": int(len(sim.trips)), "sensor_records": int(len(sim.sensors)), "taxi_trips": int(len(sim.taxi)),
               "jams_true": int(len(sim.jams)), "stops": len(CITY.nodes), "edges": len(CITY.edges),
               "routes": len(CITY.routes), "timings": {k: round(v, 2) for k, v in T.items()}}
    store.set_metric("summary", summary)
    log(f"Готово за {T['total_s']:.1f} с")
    return summary
