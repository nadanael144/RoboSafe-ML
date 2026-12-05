"""Synthetic telemetry generator.

Simulates many short driving/navigation *episodes* with a simple kinematic
model. Ground-truth risk labels are derived from the **true** state, while the
model inputs are **noisy sensor measurements** of that state, so the learning
problem is realistic: labels are not a deterministic function of the features.

Edge cases covered: sudden obstacle cut-ins, lead vehicle emergency braking,
sharp turns (some taken too fast), narrow corridors, transient side
intrusions, front-sensor dropouts (missed returns) and missing readings (NaN).

Usage::

    python -m robosafe.generate_data --n-rows 3000 --seed 42 --output data/telemetry.csv
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from robosafe.features import FloatArray, add_engineered_features
from robosafe.schema import ALL_COLUMNS, RISK_LABELS, SENSOR_FEATURES, TARGET_COLUMN, validate_telemetry

logger = logging.getLogger(__name__)

SCENARIOS: Final[tuple[str, ...]] = ("cruise", "following", "cut_in", "sharp_turn", "narrow_corridor")
SCENARIO_PROBS: Final[tuple[float, ...]] = (0.25, 0.25, 0.20, 0.15, 0.15)

WHEELBASE_M: Final[float] = 2.7
MAX_SPEED_MPS: Final[float] = 20.0
MAX_ACCEL_MPS2: Final[float] = 1.5
MAX_COMFORT_DECEL_MPS2: Final[float] = 4.0
MAX_STEER_DEG: Final[float] = 35.0

# Ground-truth risk policy (applied to the true, noise-free state).
HIGH_TTC_S: Final[float] = 2.2
CAUTION_TTC_S: Final[float] = 4.0
HIGH_FRONT_M: Final[float] = 3.5
CAUTION_FRONT_M: Final[float] = 6.0
HIGH_CLEARANCE_M: Final[float] = 0.35
CAUTION_CLEARANCE_M: Final[float] = 0.6
HIGH_BRAKING_MARGIN_M: Final[float] = -3.0
HIGH_LAT_ACCEL_MPS2: Final[float] = 4.0
CAUTION_LAT_ACCEL_MPS2: Final[float] = 2.5


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters controlling dataset generation."""

    n_rows: int = 3000
    seed: int = 42
    dt_s: float = 0.2
    min_episode_steps: int = 35
    max_episode_steps: int = 65
    sensor_max_range_m: float = 60.0
    dropout_rate: float = 0.01  # front sensor misses the obstacle (reads max range)
    missing_rate: float = 0.005  # per-channel probability of a NaN reading

    def __post_init__(self) -> None:
        if self.n_rows < 1:
            raise ValueError("n_rows must be positive.")
        if not 0 < self.min_episode_steps <= self.max_episode_steps:
            raise ValueError("Require 0 < min_episode_steps <= max_episode_steps.")
        if self.max_episode_steps < 25:
            raise ValueError("max_episode_steps must be at least 25.")


def _assign_risk_level(true_state: pd.DataFrame) -> FloatArray:
    """Map the true (noise-free) state to a risk level in {0, 1, 2}."""
    s = add_engineered_features(true_state)
    front = s["front_distance_m"].to_numpy()
    speed = s["speed_mps"].to_numpy()
    ttc = s["time_to_collision_s"].to_numpy()
    clear = s["lateral_clearance_min"].to_numpy()
    margin = s["braking_margin_m"].to_numpy()
    lat_acc = np.abs(s["lateral_accel_mps2"].to_numpy())

    high = (
        (ttc < HIGH_TTC_S)
        | ((front < HIGH_FRONT_M) & (speed > 0.5))
        | (clear < HIGH_CLEARANCE_M)
        | (margin < HIGH_BRAKING_MARGIN_M)
        | (lat_acc > HIGH_LAT_ACCEL_MPS2)
    )
    caution = (
        (ttc < CAUTION_TTC_S)
        | (margin < 0.0)
        | ((front < CAUTION_FRONT_M) & (speed > 1.0))
        | (clear < CAUTION_CLEARANCE_M)
        | (lat_acc > CAUTION_LAT_ACCEL_MPS2)
    )
    return np.where(high, 2, np.where(caution, 1, 0)).astype(np.int64)


def _simulate_episode(
    rng: np.random.Generator,
    cfg: GeneratorConfig,
    episode_id: int,
    n_steps: int,
    scenario: str,
) -> pd.DataFrame:
    """Simulate one episode and return noisy measurements plus the risk label."""
    dt = cfg.dt_s
    max_range = cfg.sensor_max_range_m

    # --- Ego / lead obstacle setup -------------------------------------------------
    target_speed = float(rng.uniform(4.0, 15.0))
    speed = float(rng.uniform(0.6, 1.0)) * target_speed
    has_lead = scenario == "following" or rng.random() < 0.3
    gap = float(rng.uniform(12.0, 55.0)) if has_lead else max_range
    lead_speed = target_speed * float(rng.uniform(0.5, 1.05))
    cut_in_step = int(rng.integers(n_steps // 4, 3 * n_steps // 4)) if scenario == "cut_in" else -1
    lead_brake_start = int(rng.integers(5, n_steps - 15)) if scenario == "following" and rng.random() < 0.5 else -1
    lead_brake_len = int(rng.integers(4, 9))

    # --- Lateral / steering setup --------------------------------------------------
    free_space = float(rng.uniform(1.2, 2.2) if scenario == "narrow_corridor" else rng.uniform(2.4, 4.4))
    careful_driver = bool(rng.random() < 0.7)  # slows down for turns
    turn_start, turn_len, turn_target = -1, 0, 0.0
    if scenario == "sharp_turn":
        turn_start = int(rng.integers(5, n_steps - 20))
        turn_len = int(rng.integers(6, 15))
        turn_target = float(rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 25.0))
    intrusion_start = int(rng.integers(0, n_steps)) if rng.random() < 0.25 else -1
    intrusion_len = int(rng.integers(3, 9))
    intrusion_side = float(rng.choice([-1.0, 1.0]))
    intrusion_clear = float(rng.uniform(0.15, 0.7))

    steer = 0.0
    offset = 0.0  # lateral offset from lane centre; positive = towards the left

    # True (noise-free) state per step.
    t_front, t_left, t_right = [], [], []
    t_speed, t_steer, t_yaw, t_closing = [], [], [], []

    for t in range(n_steps):
        # Discrete events.
        if t == cut_in_step:  # sudden cut-in by a slower road user
            gap = float(rng.uniform(2.5, 8.0))
            lead_speed = speed * float(rng.uniform(0.3, 0.8))
        elif gap >= max_range and rng.random() < 0.02:  # new obstacle enters range
            gap = float(rng.uniform(30.0, max_range - 5.0))
            lead_speed = target_speed * float(rng.uniform(0.4, 1.0))
        if lead_brake_start <= t < lead_brake_start + lead_brake_len:  # lead emergency braking
            lead_speed = max(0.0, lead_speed - 4.0 * dt)

        lead_present = gap < max_range
        closing = (speed - lead_speed) if lead_present else 0.0

        # Steering and lateral position.
        if turn_start <= t < turn_start + turn_len:
            steer += 0.5 * (turn_target - steer) + float(rng.normal(0.0, 0.3))
        else:
            steer = 0.85 * steer + float(rng.normal(0.0, 0.5))
        steer = float(np.clip(steer, -MAX_STEER_DEG, MAX_STEER_DEG))
        yaw_dps = float(np.degrees(speed / WHEELBASE_M * np.tan(np.radians(steer))))

        half = 0.45 * free_space
        offset = float(np.clip(0.9 * offset + rng.normal(0.0, 0.04 + 0.004 * abs(steer)), -half, half))
        left, right = free_space / 2.0 - offset, free_space / 2.0 + offset
        if intrusion_start <= t < intrusion_start + intrusion_len:
            if intrusion_side < 0:
                left = min(left, intrusion_clear)
            else:
                right = min(right, intrusion_clear)

        t_front.append(gap)
        t_left.append(left)
        t_right.append(right)
        t_speed.append(speed)
        t_steer.append(steer)
        t_yaw.append(yaw_dps)
        t_closing.append(closing)

        # Ego controller: brake for hazards (with some inattention), else track speed.
        ttc_true = gap / closing if closing > 0.1 else np.inf
        hazard = lead_present and (ttc_true < 3.5 or gap < 5.0)
        if hazard and rng.random() < 0.85:
            accel = -float(rng.uniform(2.0, 6.0))
        else:
            desired = target_speed
            if careful_driver and abs(steer) > 8.0:
                desired = min(target_speed, 4.0)
            accel = float(np.clip(0.6 * (desired - speed), -MAX_COMFORT_DECEL_MPS2, MAX_ACCEL_MPS2))
        speed = float(np.clip(speed + accel * dt, 0.0, MAX_SPEED_MPS))
        lead_speed = float(np.clip(lead_speed + rng.normal(0.0, 0.15), 0.0, MAX_SPEED_MPS))
        if lead_present:
            gap = float(np.clip(gap - (speed - lead_speed) * dt, 0.5, max_range))

    true_state = pd.DataFrame(
        {
            "front_distance_m": t_front,
            "left_distance_m": t_left,
            "right_distance_m": t_right,
            "speed_mps": t_speed,
            "steering_angle_deg": t_steer,
            "yaw_rate_dps": t_yaw,
            "distance_closing_rate_mps": t_closing,
        }
    )
    risk = _assign_risk_level(true_state)

    # --- Sensor model: noise, front dropouts, missing readings ---------------------
    g = true_state["front_distance_m"].to_numpy()
    lft = true_state["left_distance_m"].to_numpy()
    rgt = true_state["right_distance_m"].to_numpy()
    front_m = np.clip(g + rng.normal(0.0, 0.05 + 0.01 * g), 0.0, max_range)
    front_m = np.where(rng.random(n_steps) < cfg.dropout_rate, max_range, front_m)

    measured = pd.DataFrame(
        {
            "front_distance_m": front_m,
            "left_distance_m": np.clip(lft + rng.normal(0.0, 0.03 + 0.01 * lft), 0.0, max_range),
            "right_distance_m": np.clip(rgt + rng.normal(0.0, 0.03 + 0.01 * rgt), 0.0, max_range),
            "speed_mps": np.clip(true_state["speed_mps"] + rng.normal(0.0, 0.15, n_steps), 0.0, None),
            "steering_angle_deg": true_state["steering_angle_deg"] + rng.normal(0.0, 0.5, n_steps),
            "yaw_rate_dps": true_state["yaw_rate_dps"] + rng.normal(0.0, 1.0, n_steps),
            "distance_closing_rate_mps": true_state["distance_closing_rate_mps"] + rng.normal(0.0, 0.3, n_steps),
        }
    )
    for col in SENSOR_FEATURES:
        measured.loc[rng.random(n_steps) < cfg.missing_rate, col] = np.nan

    measured = add_engineered_features(measured)
    measured.insert(0, "episode_id", episode_id)
    measured.insert(1, "step", np.arange(n_steps))
    measured.insert(2, "timestamp_s", np.arange(n_steps) * dt)
    measured.insert(3, "scenario", scenario)
    measured[TARGET_COLUMN] = risk
    return measured


def generate_telemetry(cfg: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a reproducible telemetry dataset with exactly ``cfg.n_rows`` rows.

    Episodes are generated until enough rows exist; the last episode is truncated.
    """
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)

    episodes: list[pd.DataFrame] = []
    total, episode_id = 0, 0
    while total < cfg.n_rows:
        n_steps = int(rng.integers(cfg.min_episode_steps, cfg.max_episode_steps + 1))
        scenario = str(rng.choice(SCENARIOS, p=SCENARIO_PROBS))
        episodes.append(_simulate_episode(rng, cfg, episode_id, n_steps, scenario))
        total += n_steps
        episode_id += 1

    df = pd.concat(episodes, ignore_index=True).iloc[: cfg.n_rows]
    df = df[ALL_COLUMNS].round(4).reset_index(drop=True)
    validate_telemetry(df)
    return df


def write_telemetry(df: pd.DataFrame, path: Path) -> None:
    """Write the dataset to ``path`` (parent directories are created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m robosafe.generate_data",
        description="Generate a synthetic vehicle/robot telemetry dataset.",
    )
    parser.add_argument("--n-rows", type=int, default=GeneratorConfig.n_rows, help="Total rows (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=GeneratorConfig.seed, help="Random seed (default: %(default)s).")
    parser.add_argument("--output", type=Path, default=Path("data/telemetry.csv"), help="Output CSV path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_arg_parser().parse_args(argv)

    df = generate_telemetry(GeneratorConfig(n_rows=args.n_rows, seed=args.seed))
    write_telemetry(df, args.output)

    dist = df[TARGET_COLUMN].value_counts(normalize=True).sort_index()
    summary = ", ".join(f"{RISK_LABELS[int(k)]}={v:.1%}" for k, v in dist.items())
    logger.info("Wrote %d rows / %d episodes to %s", len(df), df["episode_id"].nunique(), args.output)
    logger.info("Class balance: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
