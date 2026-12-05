"""Engineered safety features.

These functions are shared by the data generator (which also applies them to
the *true* state to derive labels) and by any future inference code, so that
training and serving compute features identically.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

TTC_CAP_S: Final[float] = 30.0  # TTC reported when no closing motion
CLOSING_EPS_MPS: Final[float] = 0.1  # closing rates below this count as "not closing"
COMFORT_DECEL_MPS2: Final[float] = 5.0  # deceleration assumed for braking distance


def time_to_collision(
    front_distance_m: FloatArray,
    closing_rate_mps: FloatArray,
    cap_s: float = TTC_CAP_S,
) -> FloatArray:
    """Seconds until impact at the current closing rate, capped at ``cap_s``.

    NaN inputs propagate to NaN. A non-closing obstacle yields ``cap_s``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where(closing_rate_mps > CLOSING_EPS_MPS, front_distance_m / closing_rate_mps, cap_s)
    ttc = np.minimum(ttc, cap_s)
    return np.where(np.isnan(front_distance_m) | np.isnan(closing_rate_mps), np.nan, ttc)


def add_engineered_features(df: pd.DataFrame, ttc_cap_s: float = TTC_CAP_S) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered safety features appended.

    Requires the raw sensor columns. Added columns:

    * ``time_to_collision_s``: front distance / closing rate (capped).
    * ``lateral_clearance_min``: smaller of left/right clearance. If one side is
      missing the other is used; NaN only if both are missing.
    * ``braking_margin_m``: front distance minus the stopping distance at the
      current speed; negative means the obstacle cannot be avoided by braking.
    * ``lateral_accel_mps2``: ``speed * yaw_rate`` (rad/s).
    """
    front = df["front_distance_m"].to_numpy(dtype=float)
    closing = df["distance_closing_rate_mps"].to_numpy(dtype=float)
    left = df["left_distance_m"].to_numpy(dtype=float)
    right = df["right_distance_m"].to_numpy(dtype=float)
    speed = df["speed_mps"].to_numpy(dtype=float)
    yaw = df["yaw_rate_dps"].to_numpy(dtype=float)

    out = df.copy()
    out["time_to_collision_s"] = time_to_collision(front, closing, ttc_cap_s)
    out["lateral_clearance_min"] = np.fmin(left, right)
    out["braking_margin_m"] = front - speed**2 / (2.0 * COMFORT_DECEL_MPS2)
    out["lateral_accel_mps2"] = speed * np.radians(yaw)
    return out
