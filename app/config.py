"""Конфігурація системи ZT Transport (параметри задаються змінними середовища ZT_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.getenv("ZT_DB", DATA_DIR / "processed" / "zt_transport.db")))
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("ZT_MODELS", DATA_DIR / "processed" / "models")))
    seed: int = _i("ZT_SEED", 42)
    days: int = _i("ZT_DAYS", 7)                    # кількість змодельованих днів (останній — сьогодні)
    end_date: str = os.getenv("ZT_END_DATE", "")       # дата останнього дня, РРРР-ММ-ДД; порожньо — сьогодні
    gps_period_s: float = _f("ZT_GPS_PERIOD", 20.0)  # період надсилання GPS-координат
    gps_noise_m: float = _f("ZT_GPS_NOISE", 10.0)    # СКВ шуму GPS, м
    gps_outlier_p: float = _f("ZT_GPS_OUTLIERS", 0.015)
    gps_dropout_p: float = _f("ZT_GPS_DROPOUT", 0.03)
    max_speed_ms: float = _f("ZT_MAX_SPEED", 22.0)   # поріг фільтра викидів, м/с
    kalman_accel: float = _f("ZT_KALMAN_ACCEL", 0.2)  # СКВ прискорення в моделі Калмана, м/с²
    jam_ratio: float = _f("ZT_JAM_RATIO", 0.5)       # поріг правила затору (v / v_вільна)
    jam_z: float = _f("ZT_JAM_Z", -3.0)              # поріг робастної z-оцінки
    taxi_per_day: int = _i("ZT_TAXI_PER_DAY", 1500)
    max_upload_mb: int = _i("ZT_MAX_UPLOAD_MB", 50)


settings = Settings()
