"""Сховище даних (SQLite): зібрані сирі дані, результати обробки, метрики, журнал збору."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS stops (stop_id TEXT PRIMARY KEY, name TEXT, lat REAL, lon REAL, zone TEXT);
CREATE TABLE IF NOT EXISTS edges (edge INTEGER PRIMARY KEY, u TEXT, v TEXT, length REAL, vff_kmh REAL, magistral INTEGER);
CREATE TABLE IF NOT EXISTS routes (route_id TEXT PRIMARY KEY, line TEXT, name TEXT, kind TEXT, color TEXT, stops TEXT);
CREATE TABLE IF NOT EXISTS trips (trip_id TEXT PRIMARY KEY, route_id TEXT, line TEXT, day INTEGER, vehicle TEXT, sched_dep REAL);
CREATE TABLE IF NOT EXISTS stop_times (trip_id TEXT, seq INTEGER, stop TEXT, s REAL, sched_arr REAL, true_arr REAL,
    est_arr REAL, delay REAL, PRIMARY KEY (trip_id, seq));
CREATE INDEX IF NOT EXISTS idx_st_stop ON stop_times(stop);
CREATE TABLE IF NOT EXISTS gps_raw (trip_id TEXT, vehicle TEXT, route_id TEXT, day INTEGER, t REAL, lat REAL, lon REAL,
    true_lat REAL, true_lon REAL, is_outlier INTEGER, source TEXT DEFAULT 'simulator');
CREATE INDEX IF NOT EXISTS idx_gps_trip ON gps_raw(trip_id);
CREATE INDEX IF NOT EXISTS idx_gps_dt ON gps_raw(day, t);
CREATE TABLE IF NOT EXISTS gps_clean (trip_id TEXT, t REAL, lat REAL, lon REAL);
CREATE INDEX IF NOT EXISTS idx_gpsc_trip ON gps_clean(trip_id);
CREATE TABLE IF NOT EXISTS sensors (edge INTEGER, day INTEGER, bin INTEGER, speed_kmh REAL, count INTEGER,
    PRIMARY KEY (day, edge, bin));
CREATE TABLE IF NOT EXISTS jams_true (day INTEGER, edge INTEGER, start REAL, end REAL, severity REAL);
CREATE TABLE IF NOT EXISTS jams_detected (method TEXT, day INTEGER, edge INTEGER, start REAL, end REAL, mean_speed REAL);
CREATE TABLE IF NOT EXISTS taxi (trip_id TEXT PRIMARY KEY, day INTEGER, t_start REAL, t_end REAL, origin TEXT, dest TEXT,
    zone_o TEXT, zone_d TEXT, distance_m REAL, fare REAL);
CREATE TABLE IF NOT EXISTS osm_stops (osm_id INTEGER PRIMARY KEY, name TEXT, lat REAL, lon REAL, kind TEXT);
CREATE TABLE IF NOT EXISTS ingest_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT (datetime('now','localtime')),
    source TEXT, kind TEXT, accepted INTEGER, rejected INTEGER, ms REAL, note TEXT);
CREATE TABLE IF NOT EXISTS metrics (key TEXT PRIMARY KEY, value TEXT);
"""

DATA_TABLES = ("stops", "edges", "routes", "trips", "stop_times", "gps_raw", "gps_clean", "sensors", "jams_true",
               "jams_detected", "taxi", "metrics")


class Storage:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem: Optional[sqlite3.Connection] = None
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        if self.path == ":memory:":
            if self._mem is None:
                self._mem = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem.row_factory = sqlite3.Row
            yield self._mem
            self._mem.commit()
            return
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def reset(self) -> None:
        with self.conn() as c:
            for t in DATA_TABLES:
                c.execute(f"DELETE FROM {t}")

    def write_df(self, table: str, df: pd.DataFrame, replace: bool = False) -> None:
        with self.conn() as c:
            if replace:
                c.execute(f"DELETE FROM {table}")
            cols = ", ".join(df.columns)
            q = ", ".join("?" for _ in df.columns)
            c.executemany(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({q})",
                          df.astype(object).where(df.notna(), None).itertuples(index=False, name=None))

    def df(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self.conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> Optional[dict]:
        r = self.query(sql, params)
        return r[0] if r else None

    def set_metric(self, key: str, value: Any) -> None:
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO metrics VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))

    def get_metric(self, key: str, default=None):
        r = self.one("SELECT value FROM metrics WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def log(self, source: str, kind: str, accepted: int, rejected: int, ms: float, note: str = "") -> None:
        with self.conn() as c:
            c.execute("INSERT INTO ingest_log (source, kind, accepted, rejected, ms, note) VALUES (?,?,?,?,?,?)",
                      (source, kind, accepted, rejected, round(ms, 1), note))
