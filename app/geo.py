"""Геометричні функції: проєкція WGS-84 ↔ локальна метрична система, відстані, полілінії."""
from __future__ import annotations

import math

import numpy as np

LAT0, LON0 = 50.2547, 28.6587            # центр Житомира (Майдан Корольова, наближено)
M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))
EARTH_R = 6_371_000.0


def to_xy(lat, lon):
    """Локальна рівнокутна проєкція (похибка < 0,1 % у межах міста)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def to_latlon(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON


def haversine(lat1, lon1, lat2, lon2):
    """Відстань великого кола між точками, м."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


class Polyline:
    """Полілінія маршруту в метричних координатах з довжиною вздовж лінії s."""

    def __init__(self, xs, ys, scale: float = 1.0):
        """scale — коефіцієнт непрямолінійності: довжина вздовж дороги = scale × геометрична."""
        self.x, self.y = np.asarray(xs, float), np.asarray(ys, float)
        self.scale = scale
        seg = np.hypot(np.diff(self.x), np.diff(self.y)) * scale
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])

    def point_at(self, s):
        s = np.clip(np.asarray(s, float), 0, self.length)
        return np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)

    def project(self, px, py):
        """Проєкція точок на полілінію: повертає (s, відстань до лінії)."""
        px, py = np.asarray(px, float)[:, None], np.asarray(py, float)[:, None]
        ax, ay, bx, by = self.x[:-1], self.y[:-1], self.x[1:], self.y[1:]
        dx, dy = bx - ax, by - ay
        L2 = np.maximum(dx * dx + dy * dy, 1e-9)
        u = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1)
        qx, qy = ax + u * dx, ay + u * dy
        d = np.hypot(px - qx, py - qy)
        j = d.argmin(axis=1)
        rows = np.arange(len(j))
        s = self.s[j] + u[rows, j] * np.sqrt(L2[j]) * self.scale
        return s, d[rows, j]
