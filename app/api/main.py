"""REST API та веб-інтерфейс системи збору та обробки транспортних даних м. Житомира (FastAPI)."""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import pipeline
from app.city import CITY
from app.cleaning import clean_track
from app.collect.ingest import SCHEMAS, ingest
from app.collect.opendata import fetch_osm_stops
from app.config import settings
from app.eta import METHODS as ETA_METHODS, build_samples
from app.geo import to_latlon, to_xy
from app.processing import arrivals, match_trip
from app.routing import astar, city_graph, city_heuristic, dijkstra
from datetime import date

from app.simulate import BIN, NBINS, day_date, export_gtfs, set_calendar
from app.storage import Storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("zt")

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="ZT Transport — збір та обробка даних про транспорт м. Житомира", version="1.0.0",
              description="Збір (AVL/GPS, детектори, таксі, GTFS, OpenStreetMap), очищення GPS, затримки, прогноз прибуття, "
                          "виявлення заторів, пошук маршрутів")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
store = Storage(settings.db_path)
MODELS = {"m": pipeline.load_models()}
_s0 = store.get_metric("summary")
if _s0 and _s0.get("start_date"):
    set_calendar(date.fromisoformat(_s0["start_date"]))   # календар останнього запуску


def models():
    m = MODELS["m"]
    if m is None:
        raise HTTPException(409, "Дані ще не згенеровано: натисніть «Згенерувати дані» або POST /api/generate")
    return m


def hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "has_data": MODELS["m"] is not None}


class GenerateRequest(BaseModel):
    days: int = Field(7, ge=2, le=14)
    seed: int = 42
    end_date: Optional[date] = None      # останній день; за замовчуванням — сьогодні


@app.post("/api/generate")
def generate(req: GenerateRequest):
    """Моделювання транспортних потоків, збір, обробка, навчання моделей (≈ 30 с для 5 днів)."""
    summary = pipeline.run(store, days=req.days, seed=req.seed, log=log.info, end_date=req.end_date)
    MODELS["m"] = pipeline.load_models()
    return summary


@app.get("/api/summary")
def summary():
    s = store.get_metric("summary")
    if not s:
        return {"has_data": False}
    s["has_data"] = True
    if s.get("start_date"):
        set_calendar(date.fromisoformat(s["start_date"]))
    s["test_date"] = day_date(s["test_day"]).isoformat()
    s["days_list"] = [{"day": d, "date": day_date(d).isoformat()} for d in range(s["days"])]
    s["ingest"] = store.query("SELECT * FROM ingest_log ORDER BY id DESC LIMIT 20")
    s["avg_delay"] = store.one("SELECT AVG(delay) a, AVG(ABS(delay)) aa, AVG(delay > 180) late FROM stop_times "
                               "WHERE trip_id IN (SELECT trip_id FROM trips WHERE day=?)", (s["test_day"],))
    s["jams_detected"] = store.one("SELECT COUNT(*) n FROM jams_detected WHERE method='combined' AND day=?", (s["test_day"],))["n"]
    s["taxi"] = store.get_metric("taxi_stats")
    return s


@app.get("/api/network")
def network():
    routes = []
    for r in CITY.routes.values():
        if r.route_id.endswith(">"):
            lat, lon = to_latlon(r.poly.x, r.poly.y)
            routes.append({"line": r.line, "name": r.name.split(" (")[0], "color": r.color, "kind": r.kind,
                           "coords": [[float(a), float(b)] for a, b in zip(lat, lon)], "stops": r.stops})
    edges = [{"edge": e.idx, "u": e.u, "v": e.v, "length": round(e.length), "vff": round(e.vff * 3.6),
              "coords": [[CITY.nodes[e.u]["lat"], CITY.nodes[e.u]["lon"]], [CITY.nodes[e.v]["lat"], CITY.nodes[e.v]["lon"]]],
              "name": f"{CITY.nodes[e.u]['name']} — {CITY.nodes[e.v]['name']}"} for e in CITY.edges]
    return {"stops": list(CITY.nodes.values()), "routes": routes, "edges": edges,
            "route_dirs": [{"route_id": r.route_id, "name": r.name, "color": r.color} for r in CITY.routes.values()]}


@app.get("/api/state")
def state(day: int, t: float, method: str = "combined"):
    """Стан мережі в момент t: положення транспорту, швидкості на ланках, затори."""
    m = models()
    b = min(int(t // BIN), NBINS - 1)
    veh = store.query(
        "SELECT g.trip_id, tr.route_id, tr.vehicle, g.t, g.lat, g.lon FROM gps_clean g JOIN trips tr USING(trip_id) "
        "WHERE tr.day=? AND g.t BETWEEN ? AND ? ORDER BY g.t", (day, t - 90, t))
    latest = {}
    for v in veh:
        latest[v["trip_id"]] = v
    delays = {r["trip_id"]: r["delay"] for r in store.query(
        "SELECT trip_id, delay FROM stop_times WHERE est_arr <= ? AND est_arr > ? AND trip_id IN (%s)" %
        ",".join("?" * len(latest)), (t, t - 1800, *latest)) } if latest else {}
    for k, v in latest.items():
        v["delay"] = delays.get(k)
        v["line"] = v["route_id"][:-1]
    speeds = m.live[day, :, b]
    vff = np.array([e.vff * 3.6 for e in CITY.edges])
    jams = store.query("SELECT * FROM jams_detected WHERE method=? AND day=? AND start<=? AND end>?", (method, day, t, t))
    true_jams = store.query("SELECT * FROM jams_true WHERE day=? AND start<=? AND end>?", (day, t, t))
    return {"vehicles": list(latest.values()), "edge_speed": [round(float(s), 1) for s in speeds],
            "edge_ratio": [round(float(s), 2) for s in speeds / vff], "jams": jams, "true_jams": true_jams,
            "time": hms(t)}


@app.get("/api/transit/delays")
def transit_delays(day: int, route_id: str):
    if route_id not in CITY.routes:
        raise HTTPException(404, "Маршрут не знайдено")
    r = CITY.routes[route_id]
    df = store.df("SELECT st.trip_id, st.seq, st.stop, st.sched_arr, st.est_arr, st.true_arr, st.delay FROM stop_times st "
                  "JOIN trips tr USING(trip_id) WHERE tr.day=? AND tr.route_id=?", (day, route_id))
    by_stop = df.groupby("seq").agg(delay=("delay", "mean"), late=("delay", lambda x: float((x > 180).mean()))).reset_index()
    by_stop["name"] = [CITY.nodes[r.stops[i]]["name"] for i in by_stop.seq]
    df["hour"] = (df.sched_arr // 3600).astype(int)
    by_hour = df.groupby("hour").delay.mean().round(1)
    trips = df[df.seq == len(r.stops) - 1].sort_values("sched_arr").head(200)
    return {"route": r.name, "by_stop": by_stop.round(2).to_dict(orient="records"),
            "by_hour": {"hours": by_hour.index.tolist(), "delay": by_hour.tolist()},
            "accuracy_s": float((df.est_arr - df.true_arr).abs().mean()),
            "trips": [{"trip_id": x.trip_id, "sched": hms(x.sched_arr), "actual": hms(x.est_arr) if x.est_arr == x.est_arr else "—",
                       "delay": round(float(x.delay)) if x.delay == x.delay else None} for x in trips.itertuples()]}


@app.get("/api/transit/eta")
def transit_eta(day: int, t: float, stop: str):
    """Прогноз прибуття на зупинку транспортних засобів, що зараз на маршруті (за даними до моменту t)."""
    m = models()
    if stop not in CITY.nodes:
        raise HTTPException(404, "Зупинку не знайдено")
    cand = store.df("SELECT st.trip_id, st.seq, st.sched_arr, st.true_arr, tr.route_id, tr.vehicle FROM stop_times st "
                    "JOIN trips tr USING(trip_id) WHERE tr.day=? AND st.stop=? AND st.true_arr > ? AND tr.sched_dep < ? "
                    "AND tr.sched_dep > ?", (day, stop, t, t, t - 3 * 3600))
    if cand.empty:
        return {"stop": CITY.nodes[stop]["name"], "rows": []}
    gps = store.df("SELECT trip_id, t, lat, lon FROM gps_raw WHERE trip_id IN (%s) AND t <= ? ORDER BY t" %
                   ",".join("?" * len(cand)), (*cand.trip_id, t))
    stimes = store.df("SELECT trip_id, seq, stop, s, sched_arr, true_arr FROM stop_times WHERE trip_id IN (%s)" %
                      ",".join("?" * len(cand)), tuple(cand.trip_id))
    tracks, arrs = [], []
    for trip_id, g in gps.groupby("trip_id"):
        r = CITY.routes[cand.set_index("trip_id").at[trip_id, "route_id"]]
        x, y = to_xy(g.lat.values, g.lon.values)
        tc, xc, yc, _ = clean_track(g.t.values, x, y, "kalman")
        tm, sm = match_trip(r, tc, xc, yc)
        est = arrivals(r.stop_s, tm, sm)
        tracks.append(pd.DataFrame({"trip_id": trip_id, "t": tm, "s": sm}))
        st = stimes[stimes.trip_id == trip_id].sort_values("seq").assign(est_arr=est)
        arrs.append(st)
    if not tracks:
        return {"stop": CITY.nodes[stop]["name"], "rows": []}
    trips = store.df("SELECT * FROM trips WHERE trip_id IN (%s)" % ",".join("?" * len(cand)), tuple(cand.trip_id))
    X = build_samples(pd.concat(tracks), pd.concat(arrs), trips, m.ratio, at=t)
    X = X.merge(cand[["trip_id", "seq", "vehicle"]], left_on=["trip_id", "j"], right_on=["trip_id", "seq"])
    rows = []
    preds = {meth: m.eta.predict(X, meth) for meth in ETA_METHODS} if len(X) else {}
    for i, x in enumerate(X.itertuples()):
        rows.append({"trip_id": x.trip_id, "line": x.route_id[:-1], "vehicle": x.vehicle, "stops_left": int(x.n_stops),
                     "dist_km": round(x.rem_dist / 1000, 2), "delay_now": round(x.cur_delay),
                     "true_min": round(x.y_true / 60, 1),
                     **{f"{meth}_min": round(float(preds[meth][i]) / 60, 1) for meth in ETA_METHODS}})
    rows.sort(key=lambda r: r["gboost_min"])
    return {"stop": CITY.nodes[stop]["name"], "time": hms(t), "rows": rows}


@app.get("/api/traffic/edge")
def traffic_edge(day: int, edge: int):
    m = models()
    if not 0 <= edge < len(CITY.edges):
        raise HTTPException(404, "Ланку не знайдено")
    e = CITY.edges[edge]
    wk = int(day_date(day).weekday() >= 5)
    jams = store.query("SELECT * FROM jams_detected WHERE day=? AND edge=?", (day, edge))
    true_jams = store.query("SELECT * FROM jams_true WHERE day=? AND edge=?", (day, edge))
    return {"name": f"{CITY.nodes[e.u]['name']} — {CITY.nodes[e.v]['name']}", "vff": round(e.vff * 3.6),
            "times": [hms(b * BIN) for b in range(NBINS)], "speed": [round(float(v), 1) for v in m.live[day, edge]],
            "baseline": [round(float(v), 1) for v in m.jam.med[wk, edge]], "jams": jams, "true_jams": true_jams}


@app.get("/api/traffic/jams")
def traffic_jams(day: int, method: str = "combined"):
    rows = store.query("SELECT * FROM jams_detected WHERE method=? AND day=? ORDER BY start", (method, day))
    truth = store.query("SELECT * FROM jams_true WHERE day=?", (day,))
    for r in rows:
        e = CITY.edges[r["edge"]]
        r["name"] = f"{CITY.nodes[e.u]['name']} — {CITY.nodes[e.v]['name']}"
        r["from"], r["to"] = hms(r["start"]), hms(r["end"])
        r["confirmed"] = any(j["edge"] == r["edge"] and j["start"] < r["end"] and j["end"] > r["start"] for j in truth)
    return {"rows": rows, "true_count": len(truth)}


@app.get("/api/taxi")
def taxi(day: int):
    from app.taxi import demand_stats
    df = store.df("SELECT * FROM taxi WHERE day=?", (day,))
    if df.empty:
        raise HTTPException(404, "Немає даних таксі за цей день")
    stats = demand_stats(df)
    df["dur_min"] = (df.t_end - df.t_start) / 60
    df["hour"] = (df.t_start // 3600).astype(int)
    agg = df.groupby("hour")[["distance_m", "dur_min"]].sum()
    speed = ((agg.distance_m / 1000) / (agg.dur_min / 60)).round(1)
    stats["speed_by_hour"] = speed.reindex(range(24)).fillna(0).tolist()
    stats["tt_metrics"] = store.get_metric("taxi_tt")
    return stats


@app.get("/api/route")
def route(origin: str, dest: str, day: int, t: float, speeds: str = "realtime"):
    m = models()
    if origin not in CITY.nodes or dest not in CITY.nodes:
        raise HTTPException(404, "Невідомий вузол")
    if origin == dest:
        raise HTTPException(400, "Початок і кінець збігаються")
    v = m.tte.speeds(speeds, day, t, m.live)
    adj = city_graph(CITY, lambda i: float(v[i]))
    h = city_heuristic(CITY, dest, m.tte.vmax)
    runs = {"dijkstra": lambda: dijkstra(adj, origin, dest), "astar": lambda: astar(adj, origin, dest, h)}
    times: dict = {"dijkstra": [], "astar": []}
    for _ in range(30):  # повторні вимірювання: медіана стійка до пауз GC і перемикань потоків
        for algo, fn in runs.items():
            t0 = time.perf_counter()
            res = fn()
            times[algo].append(time.perf_counter() - t0)
    out = {}
    for algo, fn in runs.items():
        res = fn()
        out[algo] = {"time_us": round(float(np.median(times[algo])) * 1e6, 1), "expanded": res.expanded,
                     "cost_min": round(res.cost / 60, 2)}
    path = res.path
    dist = sum(CITY.edge_between(a, b).length for a, b in zip(path, path[1:]))
    return {"path": [{"id": p, "name": CITY.nodes[p]["name"], "lat": CITY.nodes[p]["lat"], "lon": CITY.nodes[p]["lon"]} for p in path],
            "distance_km": round(dist / 1000, 2), "algorithms": out, "speeds": speeds}


@app.get("/api/quality")
def quality(trip_id: Optional[str] = None):
    s = store.get_metric("summary")
    if not s:
        raise HTTPException(409, "Немає даних")
    if not trip_id:
        r = store.one("SELECT trip_id FROM gps_raw WHERE day=? GROUP BY trip_id HAVING SUM(is_outlier) >= 2 "
                      "ORDER BY trip_id LIMIT 1 OFFSET 7", (s["test_day"],))
        trip_id = r["trip_id"]
    g = store.df("SELECT t, lat, lon, true_lat, true_lon, is_outlier FROM gps_raw WHERE trip_id=? ORDER BY t", (trip_id,))
    x, y = to_xy(g.lat.values, g.lon.values)
    tracks = {}
    for meth in ("kalman", "hybrid"):
        tc, xc, yc, rej = clean_track(g.t.values, x, y, meth)
        la, lo = to_latlon(xc, yc)
        tracks[meth] = [[float(a), float(b)] for a, b in zip(la, lo)]
    _, _, _, rej = clean_track(g.t.values, x, y, "kalman")
    return {"trip_id": trip_id, "metrics": store.get_metric("cleaning"),
            "raw": [[r.lat, r.lon, int(r.is_outlier), int(rj)] for r, rj in zip(g.itertuples(), rej)],
            "true": [[r.true_lat, r.true_lon] for r in g.itertuples()], "tracks": tracks}


@app.get("/api/evaluation")
def evaluation():
    keys = ["cleaning", "eta", "eta_samples", "congestion", "taxi_tt", "routing_city", "summary"]
    return {k: store.get_metric(k) for k in keys}


# ---------------- збір даних ----------------
class GPSRecord(BaseModel):
    vehicle: str
    route_id: str
    day: int = 0
    t: float
    lat: float
    lon: float
    trip_id: Optional[str] = None


@app.post("/api/ingest/gps")
def ingest_gps(records: list[GPSRecord] = Body(...)):
    """Приймання пакета GPS-координат від трекерів (JSON)."""
    if not records:
        raise HTTPException(400, "Порожній пакет")
    df = pd.DataFrame([r.model_dump() if hasattr(r, "model_dump") else r.dict() for r in records])
    res = ingest(store, "gps", df, "REST API /api/ingest/gps")
    return res.__dict__


@app.post("/api/ingest/upload")
async def ingest_upload(file: UploadFile = File(...), kind: str = Form("gps")):
    """Завантаження CSV-файлу (gps | sensors | taxi)."""
    if kind not in SCHEMAS:
        raise HTTPException(400, f"kind має бути одним із {list(SCHEMAS)}")
    raw = await file.read()
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "Файл завеликий")
    try:
        df = None
        for enc in ("utf-8-sig", "cp1251"):  # UTF-8 (з BOM чи без) або CSV, збережений Excel у Windows
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")  # роздільник «,» або «;»
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("невідоме кодування файлу")
        res = ingest(store, kind, df, f"CSV: {file.filename}")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return res.__dict__


@app.get("/api/ingest/log")
def ingest_log():
    return store.query("SELECT * FROM ingest_log ORDER BY id DESC LIMIT 50")


@app.post("/api/collect/osm")
def collect_osm():
    """Завантаження реальних зупинок Житомира з OpenStreetMap (потрібен інтернет)."""
    t0 = time.perf_counter()
    try:
        stops = fetch_osm_stops()
    except Exception as exc:  # noqa: BLE001
        store.log("OpenStreetMap (Overpass API)", "osm_stops", 0, 0, (time.perf_counter() - t0) * 1000, f"помилка: {exc}")
        raise HTTPException(502, f"OpenStreetMap недоступний: {exc}") from exc
    df = pd.DataFrame(stops)
    if not df.empty:
        store.write_df("osm_stops", df, replace=True)
    store.log("OpenStreetMap (Overpass API)", "osm_stops", len(df), 0, (time.perf_counter() - t0) * 1000,
              f"з назвою: {int((df.name != '').sum()) if not df.empty else 0}")
    return {"count": len(df), "named": int((df.name != "").sum()) if not df.empty else 0}


@app.get("/api/osm_stops")
def osm_stops():
    return store.query("SELECT * FROM osm_stops")


@app.get("/api/export/gtfs")
def gtfs(day: int = 0):
    s = store.get_metric("summary")
    if not s:
        raise HTTPException(409, "Немає даних")
    trips = store.df("SELECT * FROM trips WHERE day=?", (day,))
    st = store.df("SELECT * FROM stop_times WHERE trip_id IN (SELECT trip_id FROM trips WHERE day=?)", (day,))
    data = export_gtfs(trips, st, s["days"], day=day)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename=gtfs_zhytomyr_{day_date(day).isoformat()}.zip"})
