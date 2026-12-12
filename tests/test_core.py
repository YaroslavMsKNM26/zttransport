"""Модульні тести основних алгоритмів ZT Transport."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.city import CITY
from app.cleaning import kalman_filter, median_filter, speed_filter, clean_track
from app.collect.ingest import validate
from app.congestion import CongestionDetector, label_bins, persistence
from app.eta import ETAPredictor, build_samples, eta_metrics, sensor_ratio_table
from app.geo import Polyline, haversine, to_latlon, to_xy
from app.processing import arrivals, process_trips
from app.routing import astar, city_graph, city_heuristic, dijkstra, grid_graph
from app.simulate import Simulator, export_gtfs


@pytest.fixture(scope="module")
def sim():
    return Simulator(seed=7).run(days=3, taxi_per_day=100)


# ---- геометрія та мережа ----------------------------------------------------------
def test_projection_roundtrip():
    lat, lon = 50.27, 28.70
    x, y = to_xy(lat, lon)
    la, lo = to_latlon(x, y)
    assert abs(la - lat) < 1e-9 and abs(lo - lon) < 1e-9


def test_haversine_one_degree_latitude():
    assert abs(haversine(50, 28, 51, 28) - 111_195) < 200


def test_polyline_projection():
    p = Polyline([0, 100, 100], [0, 0, 100])
    s, d = p.project(np.array([50, 110]), np.array([5, 50]))
    assert np.allclose(s, [50, 150]) and np.allclose(d, [5, 10])


def test_city_is_connected():
    adj = city_graph(CITY)
    seen, stack = {"C0"}, ["C0"]
    while stack:
        for v, _ in adj[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    assert seen == set(CITY.nodes)


# ---- симулятор і збір -------------------------------------------------------------------
def test_simulator_outputs(sim):
    assert len(sim.gps) > 10_000 and len(sim.sensors) == 3 * len(CITY.edges) * 288
    assert set(sim.trips.route_id) == set(CITY.routes)
    assert (sim.taxi.t_end > sim.taxi.t_start).all()


def test_validation_rejects_bad_records():
    df = pd.DataFrame({"vehicle": ["a", "a", "b", "c"], "route_id": "T1>", "day": 0, "t": [10, 10, 20, "x"],
                       "lat": [50.25, 50.25, 51.5, 50.25], "lon": [28.66, 28.66, 28.66, 28.66]})
    good, errors = validate("gps", df)
    assert len(good) == 1 and sum(errors.values()) == 3


def test_gtfs_export(sim):
    import io
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(export_gtfs(sim.trips, sim.stop_times, sim.days)))
    assert {"stops.txt", "routes.txt", "trips.txt", "stop_times.txt", "shapes.txt"} <= set(z.namelist())


# ---- очищення GPS ------------------------------------------------------------------
def test_speed_filter_removes_jump():
    t = np.arange(6) * 20.0
    x = np.array([0, 100, 200, 2000, 400, 500.0])
    assert speed_filter(t, x, np.zeros(6)).tolist() == [True, True, True, False, True, True]


def test_median_filter_suppresses_spike():
    mx, _ = median_filter(np.array([0, 10, 500, 30, 40.0]), np.zeros(5), 3)
    assert mx[2] == 30


def test_kalman_rejects_outlier_and_tracks():
    rng = np.random.default_rng(0)
    t = np.arange(60) * 20.0
    x, y = t * 8 + rng.normal(0, 10, 60), rng.normal(0, 10, 60)
    x[30] += 600
    kx, ky, acc = kalman_filter(t, x, y)
    assert not acc[30] and np.sqrt(np.mean((kx - t * 8) ** 2)) < 40


def test_cleaning_reduces_error(sim):
    tid = sim.gps.groupby("trip_id").is_outlier.sum().idxmax()     # рейс з викидами
    g = sim.gps[sim.gps.trip_id == tid].sort_values("t")
    x, y = to_xy(g.lat.values, g.lon.values)
    tx, ty = to_xy(g.true_lat.values, g.true_lon.values)
    raw = np.sqrt(np.mean((x - tx) ** 2 + (y - ty) ** 2))
    tc, xc, yc, _ = clean_track(g.t.values, x, y, "hybrid")
    cl = np.sqrt(np.mean((np.interp(g.t.values, tc, xc) - tx) ** 2 + (np.interp(g.t.values, tc, yc) - ty) ** 2))
    assert cl < raw / 2


# ---- обробка та прогноз ----------------------------------------------------------------
def test_arrival_interpolation():
    est = arrivals(np.array([0, 100, 200.0]), np.array([0, 10, 20, 30.0]), np.array([0, 60, 160, 230.0]), tol=0)
    assert est[0] == 0 and abs(est[1] - 14) < 1e-9 and abs(est[2] - (20 + 40 / 70 * 10)) < 1e-9


def test_processing_arrival_accuracy(sim):
    tr = sim.trips[sim.trips.day == 0].head(40)
    _, _, arr = process_trips(sim.gps[sim.gps.trip_id.isin(tr.trip_id)], sim.stop_times[sim.stop_times.trip_id.isin(tr.trip_id)], tr)
    assert (arr.est_arr - arr.true_arr).abs().mean() < 20 and arr.est_arr.notna().mean() > 0.95


def test_eta_gboost_beats_schedule(sim):
    _, track, arr = process_trips(sim.gps, sim.stop_times, sim.trips)
    S = build_samples(track, arr, sim.trips, sensor_ratio_table(sim.sensors))
    tr, te = S[S.day < 2], S[S.day == 2]
    P = ETAPredictor().fit(tr, arr[arr.trip_id.isin(sim.trips[sim.trips.day < 2].trip_id)], sim.trips)
    mae = {m: eta_metrics(te.y_true.values, P.predict(te, m))["mae"] for m in ("schedule", "gboost")}
    assert mae["gboost"] < mae["schedule"] / 2


# ---- затори --------------------------------------------------------------------------------
def test_persistence_filter():
    s = pd.DataFrame({"day": 0, "edge": 0, "bin": range(6)})
    assert persistence(s, np.array([1, 0, 1, 1, 0, 1]), 2).tolist() == [0, 0, 1, 1, 0, 0]


def test_combined_detector_quality(sim):
    det = CongestionDetector().fit(sim.sensors[sim.sensors.day < 2])
    te = (sim.sensors.day == 2).values
    y = label_bins(sim.sensors, sim.jams)[te]
    p = det.predict(sim.sensors[te].reset_index(drop=True), "combined")
    tp = ((p == 1) & (y == 1)).sum()
    assert y.sum() == 0 or tp / max(y.sum(), 1) > 0.5


# ---- маршрути -------------------------------------------------------------------------------
def test_dijkstra_and_astar_agree():
    adj = city_graph(CITY)
    vmax = max(e.vff for e in CITY.edges) * 1.05
    for a, b in [("W4", "E5"), ("NW4", "SE4"), ("S3", "NE4")]:
        d, s = dijkstra(adj, a, b), astar(adj, a, b, city_heuristic(CITY, b, vmax))
        assert abs(d.cost - s.cost) < 1e-9 and s.expanded <= d.expanded


def test_astar_on_grid_expands_less():
    g, heur = grid_graph(40, np.random.default_rng(1))
    d, a = dijkstra(g, (0, 0), (39, 39)), astar(g, (0, 0), (39, 39), heur((39, 39)))
    assert abs(d.cost - a.cost) < 1e-9 and a.expanded < d.expanded
