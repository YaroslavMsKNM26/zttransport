"""Схематична модель транспортної мережі м. Житомира.

Назви районів, вулиць і маршрутів — реальні; координати вузлів — наближені
(задані зміщенням від центру міста, км). Модель використовується симулятором
і як граф для пошуку маршрутів. Реальні координати зупинок можна завантажити
модулем app.collect.opendata (OpenStreetMap).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.geo import Polyline, haversine, to_latlon

# id: (назва, x_км (схід), y_км (північ), зона таксі)
NODES: dict[str, tuple[str, float, float, str]] = {
    "C0": ("Майдан Корольова", 0.0, 0.0, "Центр"),
    "W1": ("Соборний майдан", -0.6, 0.1, "Центр"),
    "E1": ("Житній ринок", 0.8, 0.3, "Центр"),
    "N1": ("Новий бульвар", 0.1, 1.0, "Центр"),
    "S1": ("вул. Велика Бердичівська", 0.1, -0.9, "Центр"),
    "NE1": ("вул. Пушкінська", 0.9, 1.0, "Центр"),
    "NW1": ("вул. Хлібна", -0.8, 0.9, "Центр"),
    "SE1": ("вул. Небесної Сотні", 0.9, -0.6, "Центр"),
    "E2": ("Майдан Перемоги", 1.6, 0.5, "Київська"),
    "E3": ("вул. Київська / вул. Шкільна", 2.5, 0.6, "Київська"),
    "E4": ("Автостанція", 3.4, 0.7, "Київська"),
    "E5": ("Промзона (вул. Київська)", 4.4, 0.9, "Київська"),
    "NE2": ("Залізничний вокзал", 1.9, 1.8, "Вокзал"),
    "NE3": ("Крошня", 2.6, 3.0, "Крошня"),
    "NE4": ("Крошня-Північ", 3.0, 3.9, "Крошня"),
    "N2": ("Мальованка", 0.0, 2.0, "Мальованка"),
    "N3": ("вул. Покровська", 0.2, 3.0, "Мальованка"),
    "NW2": ("вул. Шевченка", -1.5, 1.6, "Богунія"),
    "NW3": ("Богунія", -2.3, 2.4, "Богунія"),
    "NW4": ("Богунія-Північ", -2.9, 3.2, "Богунія"),
    "W2": ("вул. Чуднівська", -1.5, -0.4, "Корбутівка"),
    "W3": ("Корбутівка", -2.6, -0.6, "Корбутівка"),
    "W4": ("Смолянка", -3.6, -0.9, "Корбутівка"),
    "S2": ("вул. Польова", 0.0, -1.9, "Польова"),
    "S3": ("Мікрорайон Маликова", 0.6, -2.9, "Польова"),
    "SE2": ("вул. Святослава Ріхтера", 1.8, -1.3, "Південний схід"),
    "SE3": ("Смокова", 2.6, -2.1, "Південний схід"),
    "SE4": ("Промислова", 3.4, -2.6, "Південний схід"),
}

# Маршрути громадського транспорту: id -> (назва, тип, колір, послідовність вузлів, інтервал у пік / поза піком, хв)
ROUTES: dict[str, tuple[str, str, str, list[str], int, int]] = {
    "T1": ("Тролейбус №1", "trolleybus", "#c0392b", ["W4", "W3", "W2", "W1", "C0", "E1", "E2", "E3", "E4", "E5"], 8, 12),
    "T2": ("Тролейбус №2", "trolleybus", "#2f5fd0", ["NW4", "NW3", "NW2", "NW1", "C0", "S1", "S2", "S3"], 10, 15),
    "T4": ("Тролейбус №4", "trolleybus", "#8e44ad", ["NE4", "NE3", "NE2", "NE1", "C0", "W1", "W2", "W3"], 10, 15),
    "A5": ("Автобус №5", "bus", "#d98a00", ["N3", "N2", "N1", "C0", "SE1", "SE2", "SE3", "SE4"], 10, 15),
    "A30": ("Автобус №30", "bus", "#2f7d4f", ["NW3", "NW2", "N2", "NE2", "E3", "SE2", "S2"], 12, 20),
    "A49": ("Автобус №49", "bus", "#16a085", ["W3", "W2", "S2", "SE2", "E3", "NE2"], 12, 20),
}

# Додаткові ланки дорожньої мережі (окрім ланок маршрутів)
EXTRA_EDGES = [("NE3", "N3"), ("N3", "NW3"), ("E2", "NE2"), ("S1", "SE1"), ("N1", "NW1"), ("N1", "NE1"),
               ("W1", "NW1"), ("S3", "SE3"), ("E4", "SE3")]

MAGISTRALS = {("W4", "W3"), ("W3", "W2"), ("W2", "W1"), ("W1", "C0"), ("C0", "E1"), ("E1", "E2"), ("E2", "E3"),
              ("E3", "E4"), ("E4", "E5"), ("C0", "S1"), ("S1", "S2"), ("NE1", "NE2"), ("NE2", "NE3"), ("C0", "NE1")}

DETOUR = 1.25          # коефіцієнт непрямолінійності вулиць
V_MAGISTRAL = 60.0     # швидкість вільного руху, км/год
V_STREET = 45.0


@dataclass
class Edge:
    idx: int
    u: str
    v: str
    length: float          # м
    vff: float             # м/с — швидкість вільного руху
    magistral: bool


@dataclass
class Route:
    route_id: str          # напр. "T1>" або "T1<"
    line: str
    name: str
    kind: str
    color: str
    stops: list[str]
    edges: list[int]
    poly: Polyline
    stop_s: np.ndarray     # положення зупинок уздовж маршруту, м
    headway_peak: int
    headway_off: int


@dataclass
class City:
    nodes: dict[str, dict] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    edge_index: dict[tuple[str, str], int] = field(default_factory=dict)
    routes: dict[str, Route] = field(default_factory=dict)
    zones: dict[str, list[str]] = field(default_factory=dict)

    def edge_between(self, a: str, b: str) -> Edge:
        return self.edges[self.edge_index[(a, b)]]

    def neighbors(self) -> dict[str, list[tuple[str, int]]]:
        adj: dict[str, list[tuple[str, int]]] = {n: [] for n in self.nodes}
        for e in self.edges:
            adj[e.u].append((e.v, e.idx))
            adj[e.v].append((e.u, e.idx))
        return adj


def build_city() -> City:
    c = City()
    for nid, (name, xk, yk, zone) in NODES.items():
        lat, lon = to_latlon(xk * 1000, yk * 1000)
        c.nodes[nid] = {"id": nid, "name": name, "x": xk * 1000, "y": yk * 1000,
                        "lat": round(float(lat), 6), "lon": round(float(lon), 6), "zone": zone}
        c.zones.setdefault(zone, []).append(nid)

    pairs: list[tuple[str, str]] = []
    for _, _, _, seq, _, _ in ROUTES.values():
        pairs += list(zip(seq, seq[1:]))
    pairs += EXTRA_EDGES
    seen = set()
    for a, b in pairs:
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        na, nb = c.nodes[a], c.nodes[b]
        L = float(haversine(na["lat"], na["lon"], nb["lat"], nb["lon"])) * DETOUR
        mag = (a, b) in MAGISTRALS or (b, a) in MAGISTRALS
        e = Edge(len(c.edges), a, b, L, (V_MAGISTRAL if mag else V_STREET) / 3.6, mag)
        c.edges.append(e)
        c.edge_index[(a, b)] = c.edge_index[(b, a)] = e.idx

    for line, (name, kind, color, seq, hp, ho) in ROUTES.items():
        for direction, stops in ((">", seq), ("<", seq[::-1])):
            xs = [c.nodes[s]["x"] for s in stops]
            ys = [c.nodes[s]["y"] for s in stops]
            poly = Polyline(xs, ys, scale=DETOUR)   # довжина вздовж вулиць
            edges = [c.edge_index[(a, b)] for a, b in zip(stops, stops[1:])]
            rid = f"{line}{direction}"
            c.routes[rid] = Route(rid, line, f"{name} ({c.nodes[stops[0]]['name']} → {c.nodes[stops[-1]]['name']})",
                                  kind, color, stops, edges, poly, poly.s.copy(), hp, ho)
    return c


CITY = build_city()
