"""Метрики якості для всіх етапів обробки транспортних даних."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.cleaning import METHODS as CLEAN_METHODS, clean_track
from app.geo import to_xy
from app.processing import process_trips


def prf(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def cleaning_quality(gps: pd.DataFrame, stop_times: pd.DataFrame, trips: pd.DataFrame, methods=CLEAN_METHODS) -> dict:
    """Для кожного методу: RMSE положення, RMSE швидкості, виявлення викидів, похибка моментів прибуття."""
    out = {}
    groups = [(tid, g.sort_values("t")) for tid, g in gps.groupby("trip_id", sort=False)]
    for m in methods:
        se, sp_se, n_pts = 0.0, 0.0, 0
        y_out, y_rej = [], []
        for tid, g in groups:
            t = g.t.values
            x, y = to_xy(g.lat.values, g.lon.values)
            tx, ty = to_xy(g.true_lat.values, g.true_lon.values)
            tc, xc, yc, rej = clean_track(t, x, y, m)
            if len(tc) < 2:
                continue
            ex, ey = np.interp(t, tc, xc), np.interp(t, tc, yc)
            se += float(np.sum((ex - tx) ** 2 + (ey - ty) ** 2))
            n_pts += len(t)
            dt = np.maximum(np.diff(t), 1e-3)
            v_est = np.hypot(np.diff(ex), np.diff(ey)) / dt
            v_true = np.hypot(np.diff(tx), np.diff(ty)) / dt
            sp_se += float(np.sum((v_est - v_true) ** 2))
            y_out.append(g.is_outlier.values)
            y_rej.append(rej)
        _, _, arr = process_trips(gps, stop_times, trips, m)
        err = (arr.est_arr - arr.true_arr).abs()
        det = prf(np.concatenate(y_out), np.concatenate(y_rej))
        out[m] = {"pos_rmse": float(np.sqrt(se / max(n_pts, 1))), "speed_rmse": float(np.sqrt(sp_se / max(n_pts, 1))),
                  "outlier_precision": det["precision"], "outlier_recall": det["recall"],
                  "arr_mae": float(err.mean()), "arr_p95": float(err.quantile(0.95)),
                  "arr_coverage": float(arr.est_arr.notna().mean())}
    return out
