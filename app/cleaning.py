"""Очищення GPS-треків транспортних засобів.

Методи (порівнюються в експерименті E1):
  * raw       — без обробки;
  * speed     — відкидання точок, що вимагають нереальної швидкості руху від попередньої прийнятої точки;
  * median    — фільтр швидкості + ковзний медіанний фільтр координат (вікно 3);
  * kalman    — фільтр Калмана з моделлю сталої швидкості: вимірювання, інновація якого за відстанню
                Махаланобіса перевищує поріг χ²(2; 0,999), вважається викидом (gating);
  * hybrid    — запропонований комбінований метод: відкидання викидів фільтром Калмана + медіанний фільтр.
"""
from __future__ import annotations

import numpy as np

from app.config import settings

CHI2_2DOF_999 = 13.82   # квантиль χ²(2) рівня 0,999


def speed_filter(t, x, y, vmax: float = settings.max_speed_ms):
    """Повертає маску прийнятих точок."""
    n = len(t)
    keep = np.ones(n, bool)
    last = 0
    for i in range(1, n):
        dt = max(t[i] - t[last], 1e-3)
        if np.hypot(x[i] - x[last], y[i] - y[last]) / dt > vmax:
            keep[i] = False
        else:
            last = i
    return keep


def median_filter(x, y, w: int = 5):
    if len(x) < 3:
        return x.copy(), y.copy()
    k = w // 2
    xp, yp = np.pad(x, k, mode="edge"), np.pad(y, k, mode="edge")
    win_x = np.lib.stride_tricks.sliding_window_view(xp, w)
    win_y = np.lib.stride_tricks.sliding_window_view(yp, w)
    return np.median(win_x, axis=1), np.median(win_y, axis=1)


def kalman_filter(t, x, y, sigma_meas: float = settings.gps_noise_m, sigma_acc: float = settings.kalman_accel,
                  gate: float = CHI2_2DOF_999):
    """Фільтр Калмана, стан [x, y, vx, vy]. Повертає (x̂, ŷ, маска прийнятих вимірювань)."""
    n = len(t)
    xs, ys = np.empty(n), np.empty(n)
    accepted = np.ones(n, bool)
    s = np.array([x[0], y[0], 0.0, 0.0])
    P = np.diag([sigma_meas ** 2, sigma_meas ** 2, 25.0, 25.0])
    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    R = np.eye(2) * sigma_meas ** 2
    xs[0], ys[0] = x[0], y[0]
    rejected_run = 0
    for i in range(1, n):
        dt = max(t[i] - t[i - 1], 1.0)
        Fm = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        q = sigma_acc ** 2
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * q
        s = Fm @ s
        P = Fm @ P @ Fm.T + Q
        z = np.array([x[i], y[i]])
        innov = z - H @ s
        S = H @ P @ H.T + R
        d2 = float(innov @ np.linalg.solve(S, innov))
        if d2 > gate and rejected_run < 3:
            accepted[i] = False          # вимірювання вважається викидом — лише прогноз
            rejected_run += 1
        elif d2 > gate:
            # три відхилення поспіль — модель втратила трек: повторна ініціалізація за вимірюванням
            s = np.array([x[i], y[i], 0.0, 0.0])
            P = np.diag([sigma_meas ** 2, sigma_meas ** 2, 25.0, 25.0])
            rejected_run = 0
        else:
            rejected_run = 0
            K = P @ H.T @ np.linalg.inv(S)
            s = s + K @ innov
            P = (np.eye(4) - K @ H) @ P
        xs[i], ys[i] = s[0], s[1]
    return xs, ys, accepted


METHODS = ("raw", "speed", "median", "kalman", "hybrid")


def clean_track(t, x, y, method: str = "kalman"):
    """Очищення одного треку. Повертає (t, x, y, маска_викидів_для_вхідних_точок)."""
    t, x, y = np.asarray(t, float), np.asarray(x, float), np.asarray(y, float)
    n = len(t)
    if method == "raw" or n < 2:
        return t, x, y, np.zeros(n, bool)
    if method == "speed":
        keep = speed_filter(t, x, y)
        return t[keep], x[keep], y[keep], ~keep
    if method == "median":
        keep = speed_filter(t, x, y)
        mx, my = median_filter(x[keep], y[keep], 3)
        return t[keep], mx, my, ~keep
    if method == "kalman":
        _, _, acc = kalman_filter(t, x, y)
        return t[acc], x[acc], y[acc], ~acc
    if method == "kalman_smooth":            # згладжена оцінка стану (досліджувальний варіант)
        kx, ky, acc = kalman_filter(t, x, y)
        return t, kx, ky, ~acc
    if method == "hybrid":
        _, _, acc = kalman_filter(t, x, y)
        mx, my = median_filter(x[acc], y[acc], 3)
        return t[acc], mx, my, ~acc
    raise ValueError(method)
