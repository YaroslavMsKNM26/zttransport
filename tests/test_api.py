"""Інтеграційні тести REST API (генерація даних за 2 дні)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.main import app

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def generated():
    r = client.post("/api/generate", json={"days": 2, "seed": 3})
    assert r.status_code == 200
    return r.json()


def test_summary_and_network():
    s = client.get("/api/summary").json()
    assert s["has_data"] and s["gps_points"] > 0
    n = client.get("/api/network").json()
    assert len(n["stops"]) == 28 and len(n["routes"]) == 6


def test_state_transit_traffic_taxi():
    assert client.get("/api/state", params={"day": 1, "t": 30000}).json()["vehicles"]
    assert client.get("/api/transit/delays", params={"day": 1, "route_id": "T1>"}).json()["by_stop"]
    assert client.get("/api/transit/eta", params={"day": 1, "t": 30000, "stop": "C0"}).status_code == 200
    assert len(client.get("/api/traffic/edge", params={"day": 1, "edge": 0}).json()["speed"]) == 288
    assert client.get("/api/taxi", params={"day": 1}).json()["trips"] > 0


def test_route_and_quality_and_eval():
    r = client.get("/api/route", params={"origin": "W4", "dest": "NE3", "day": 1, "t": 30000}).json()
    assert r["path"][0]["id"] == "W4" and r["algorithms"]["astar"]["cost_min"] == r["algorithms"]["dijkstra"]["cost_min"]
    assert "hybrid" in client.get("/api/quality").json()["metrics"]
    e = client.get("/api/evaluation").json()
    assert {"eta", "congestion", "taxi_tt", "cleaning"} <= set(e)


def test_ingest_and_gtfs():
    r = client.post("/api/ingest/gps", json=[{"vehicle": "T", "route_id": "T1>", "t": 100, "lat": 50.25, "lon": 28.66},
                                             {"vehicle": "T", "route_id": "T1>", "t": 120, "lat": 49.0, "lon": 28.66}])
    assert r.json()["accepted"] == 1 and r.json()["rejected"] == 1
    csv = b"edge,day,bin,speed_kmh,count\n0,0,0,45,10\n0,0,1,400,10\n"
    r = client.post("/api/ingest/upload", files={"file": ("s.csv", csv)}, data={"kind": "sensors"})
    assert r.json()["accepted"] == 1
    # CSV з Excel у Windows: BOM, роздільник «;»
    csv_win = "\ufeffedge;day;bin;speed_kmh;count\r\n0;0;2;40;8\r\n".encode("utf-8")
    r = client.post("/api/ingest/upload", files={"file": ("w.csv", csv_win)}, data={"kind": "sensors"})
    assert r.json()["accepted"] == 1
    g = client.get("/api/export/gtfs", params={"day": 0})
    assert g.status_code == 200 and g.content[:2] == b"PK"


def test_errors():
    assert client.get("/api/route", params={"origin": "X", "dest": "C0", "day": 0, "t": 0}).status_code == 404
    assert client.post("/api/generate", json={"days": 1}).status_code == 422
