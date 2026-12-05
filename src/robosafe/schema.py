"""Single source of truth for the telemetry schema and validation."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

GROUP_COLUMN: Final[str] = "episode_id"
TARGET_COLUMN: Final[str] = "risk_level"

#: Raw (noisy) sensor channels.
SENSOR_FEATURES: Final[tuple[str, ...]] = (
    "front_distance_m",
    "left_distance_m",
    "right_distance_m",
    "speed_mps",
    "steering_angle_deg",
    "yaw_rate_dps",
    "distance_closing_rate_mps",
)

#: Safety features derived from the sensor channels (see ``features.py``).
ENGINEERED_FEATURES: Final[tuple[str, ...]] = (
    "time_to_collision_s",
    "lateral_clearance_min",
    "braking_margin_m",
    "lateral_accel_mps2",
)

#: Columns fed to the models.
FEATURE_COLUMNS: Final[list[str]] = [*SENSOR_FEATURES, *ENGINEERED_FEATURES]

#: Bookkeeping columns that are never used as model inputs.
METADATA_COLUMNS: Final[tuple[str, ...]] = (GROUP_COLUMN, "step", "timestamp_s", "scenario")

ALL_COLUMNS: Final[list[str]] = [*METADATA_COLUMNS, *FEATURE_COLUMNS, TARGET_COLUMN]

RISK_LABELS: Final[dict[int, str]] = {0: "Safe", 1: "Caution", 2: "High Risk"}

_NON_NEGATIVE: Final[tuple[str, ...]] = (
    "front_distance_m",
    "left_distance_m",
    "right_distance_m",
    "speed_mps",
    "time_to_collision_s",
)


def validate_telemetry(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if ``df`` does not match the telemetry schema.

    Sensor and engineered features may contain NaN (simulated sensor dropouts);
    the target and group columns may not.
    """
    if df.empty:
        raise ValueError("Telemetry dataframe is empty.")

    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Telemetry is missing required columns: {missing}")

    if df[[GROUP_COLUMN, TARGET_COLUMN]].isna().any().any():
        raise ValueError(f"'{GROUP_COLUMN}' and '{TARGET_COLUMN}' must not contain nulls.")

    if not pd.api.types.is_integer_dtype(df[GROUP_COLUMN]):
        raise ValueError(f"'{GROUP_COLUMN}' must be an integer column.")

    bad_labels = sorted(set(df[TARGET_COLUMN].unique()) - set(RISK_LABELS))
    if bad_labels:
        raise ValueError(f"'{TARGET_COLUMN}' has unexpected values: {bad_labels}")

    values = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Feature columns must not contain infinite values.")

    for col in _NON_NEGATIVE:
        if (df[col].dropna() < 0).any():
            raise ValueError(f"'{col}' must be non-negative.")
