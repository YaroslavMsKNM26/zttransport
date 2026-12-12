"""Збір відкритих даних: зупинки громадського транспорту Житомира з OpenStreetMap (Overpass API).

Потребує доступу до інтернету. Запуск з консолі:
    python -m app.collect.opendata            # завантажити й зберегти в data/external/osm_stops_zhytomyr.csv
Дані OpenStreetMap поширюються за ліцензією ODbL (© учасники OpenStreetMap).
"""
from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

from app.config import DATA_DIR

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
BBOX = (50.20, 28.55, 50.32, 28.78)   # південь, захід, північ, схід — м. Житомир
_B = "({},{},{},{})".format(*BBOX)
QUERY = f"""
[out:json][timeout:60];
(
  node["highway"="bus_stop"]{_B};
  node["public_transport"="platform"]{_B};
  node["public_transport"="stop_position"]{_B};
);
out body;
"""


def _request(url: str, timeout: int) -> dict:
    """GET-запит з параметром data; повертає JSON або піднімає виняток з діагностикою."""
    full = url + "?" + urllib.parse.urlencode({"data": QUERY.strip()})
    req = urllib.request.Request(full, headers={"User-Agent": "zt-transport-coursework/1.0 (student project)",
                                                "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            import gzip
            raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        snippet = " ".join(text.split())[:160]
        raise RuntimeError(f"сервер повернув не JSON: «{snippet}»") from None


def fetch_osm_stops(timeout: int = 90) -> list[dict]:
    errors = []
    payload = None
    for url in OVERPASS_URLS:
        try:
            payload = _request(url, timeout)
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url.split('/')[2]}: {exc}")
    if payload is None:
        raise RuntimeError("Не вдалося отримати дані з Overpass API. " + " | ".join(errors))
    stops, seen = [], set()
    for el in payload.get("elements", []):
        if el.get("type") != "node" or el["id"] in seen:
            continue
        seen.add(el["id"])
        tags = el.get("tags", {})
        kind = "trolleybus" if tags.get("trolleybus") == "yes" else ("bus" if tags.get("bus") == "yes" else "stop")
        stops.append({"osm_id": el["id"], "name": tags.get("name:uk") or tags.get("name") or "",
                      "lat": el["lat"], "lon": el["lon"], "kind": kind})
    return stops


def save_csv(stops: list[dict], path: Path | None = None) -> Path:
    path = path or DATA_DIR / "external" / "osm_stops_zhytomyr.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["osm_id", "name", "lat", "lon", "kind"])
        w.writeheader()
        w.writerows(stops)
    return path


if __name__ == "__main__":
    print("Запит до Overpass API (OpenStreetMap)...")
    s = fetch_osm_stops()
    p = save_csv(s)
    named = sum(1 for x in s if x["name"])
    print(f"Отримано {len(s)} зупинок (з назвою: {named}). Збережено: {p}")
