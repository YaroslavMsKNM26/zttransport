"""Пошук найкоротших (найшвидших) маршрутів: алгоритми Дейкстри та A*.

Граф задається списком суміжності adj[u] = [(v, w), ...]. Для A* потрібна
допустима евристика h(u) ≤ справжньої вартості шляху від u до цілі; для
мінімізації часу руху використовується h(u) = відстань_по_прямій(u, ціль) / v_max.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Hashable, Optional

Node = Hashable


@dataclass
class PathResult:
    path: list
    cost: float
    expanded: int          # кількість вузлів, вилучених з черги з пріоритетом
    algorithm: str


def _reconstruct(prev: dict, target) -> list:
    path = [target]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    return path[::-1]


def dijkstra(adj: dict, source: Node, target: Node) -> Optional[PathResult]:
    dist = {source: 0.0}
    prev: dict = {}
    pq = [(0.0, 0, source)]
    done = set()
    counter = 1
    while pq:
        d, _, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == target:
            return PathResult(_reconstruct(prev, target), d, len(done), "dijkstra")
        for v, w in adj[u]:
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, counter, v))
                counter += 1
    return None


def astar(adj: dict, source: Node, target: Node, h: Callable[[Node], float]) -> Optional[PathResult]:
    g = {source: 0.0}
    prev: dict = {}
    pq = [(h(source), 0, source)]
    done = set()
    counter = 1
    while pq:
        _, _, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        if u == target:
            return PathResult(_reconstruct(prev, target), g[u], len(done), "astar")
        gu = g[u]
        for v, w in adj[u]:
            ng = gu + w
            if ng < g.get(v, math.inf):
                g[v] = ng
                prev[v] = u
                heapq.heappush(pq, (ng + h(v), counter, v))
                counter += 1
    return None


# ---- граф міста -------------------------------------------------------------------
def city_graph(city, edge_speed: Optional[Callable[[int], float]] = None) -> dict:
    """Граф вулиць з вагою = час проїзду, с. edge_speed(idx) — поточна швидкість, м/с."""
    adj: dict = {n: [] for n in city.nodes}
    for e in city.edges:
        v = edge_speed(e.idx) if edge_speed else e.vff
        t = e.length / max(v, 0.5)
        adj[e.u].append((e.v, t))
        adj[e.v].append((e.u, t))
    return adj


def city_heuristic(city, target: str, v_max: float) -> Callable[[str], float]:
    tx, ty = city.nodes[target]["x"], city.nodes[target]["y"]

    def h(u: str) -> float:
        n = city.nodes[u]
        return math.hypot(n["x"] - tx, n["y"] - ty) / v_max
    return h


def path_edges(city, path: list[str]) -> list[int]:
    return [city.edge_index[(a, b)] for a, b in zip(path, path[1:])]


# ---- синтетичні графи для дослідження масштабованості --------------------------------
def grid_graph(n: int, rng, v_max: float = 16.7, cell: float = 200.0):
    """Ґратка n×n з випадковими вагами ≥ довжина/v_max (евристика A* допустима)."""
    adj = {(i, j): [] for i in range(n) for j in range(n)}
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                a, b = i + di, j + dj
                if a < n and b < n:
                    w = cell / (v_max * rng.uniform(0.25, 1.0))
                    adj[(i, j)].append(((a, b), w))
                    adj[(a, b)].append(((i, j), w))

    def heur(target):
        ti, tj = target
        return lambda u: math.hypot(u[0] - ti, u[1] - tj) * cell / v_max
    return adj, heur
