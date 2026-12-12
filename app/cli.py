"""Консольний інтерфейс ZT Transport.

  python -m app.cli generate --days 5     # моделювання, збір, обробка, навчання моделей
  python -m app.cli report                # підсумкові метрики з бази даних
  python -m app.cli osm                   # завантажити зупинки Житомира з OpenStreetMap
  python -m app.cli route W4 NE3 --t 08:15  # найшвидший маршрут (Дейкстра і A*)
"""
from __future__ import annotations

import argparse
import json

from app.config import settings
from app.storage import Storage


def _t(s: str) -> float:
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


def main() -> None:
    ap = argparse.ArgumentParser(description="ZT Transport — збір та обробка даних про транспорт м. Житомира")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--days", type=int, default=settings.days)
    g.add_argument("--seed", type=int, default=settings.seed)
    g.add_argument("--end", default=None, help="дата останнього дня РРРР-ММ-ДД (за замовчуванням сьогодні)")
    sub.add_parser("report")
    sub.add_parser("osm")
    r = sub.add_parser("route")
    r.add_argument("origin")
    r.add_argument("dest")
    r.add_argument("--t", default="08:15")
    r.add_argument("--speeds", default="realtime", choices=["free", "profile", "realtime"])
    a = ap.parse_args()
    store = Storage(settings.db_path)

    if a.cmd == "generate":
        from app.pipeline import run
        from datetime import date
        s = run(store, days=a.days, seed=a.seed, end_date=date.fromisoformat(a.end) if a.end else None)
        print(json.dumps(s, ensure_ascii=False, indent=2))
    elif a.cmd == "report":
        names = {"cleaning": "Очищення GPS", "eta": "Прогноз прибуття", "congestion": "Затори", "taxi_tt": "Таксі",
                 "routing_city": "Маршрути"}
        for key, title in names.items():
            m = store.get_metric(key)
            if not m:
                print("Немає даних: виконайте `python -m app.cli generate`")
                return
            print(f"\n{title}:")
            if key == "routing_city":
                print("  " + ", ".join(f"{k}={v:.2f}" for k, v in m.items()))
                continue
            for meth, v in m.items():
                print(f"  {meth:<11}" + "  ".join(f"{k}={x:.3f}" if isinstance(x, float) else f"{k}={x}" for k, x in list(v.items())[:6]))
    elif a.cmd == "osm":
        from app.collect.opendata import fetch_osm_stops, save_csv
        import pandas as pd
        stops = fetch_osm_stops()
        path = save_csv(stops)
        store.write_df("osm_stops", pd.DataFrame(stops), replace=True)
        print(f"Отримано {len(stops)} зупинок OpenStreetMap; збережено у {path} і в базу даних")
    elif a.cmd == "route":
        from app.pipeline import load_models
        from app.city import CITY
        from app.routing import astar, city_graph, city_heuristic, dijkstra
        m = load_models()
        if m is None:
            print("Немає даних: виконайте `python -m app.cli generate`")
            return
        day = m.days - 1
        v = m.tte.speeds(a.speeds, day, _t(a.t), m.live)
        adj = city_graph(CITY, lambda i: v[i])
        for name, res in (("Дейкстра", dijkstra(adj, a.origin, a.dest)),
                          ("A*", astar(adj, a.origin, a.dest, city_heuristic(CITY, a.dest, m.tte.vmax)))):
            print(f"{name:<9} {res.cost / 60:6.2f} хв  розкрито вузлів: {res.expanded:3d}  "
                  + " → ".join(CITY.nodes[p]["name"] for p in res.path))


if __name__ == "__main__":
    main()
