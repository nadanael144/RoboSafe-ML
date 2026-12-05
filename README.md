# RoboSafe-ML

[![CI](https://github.com/nadanael144/RoboSafe-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/nadanael144/RoboSafe-ML/actions/workflows/ci.yml)

Predict a **safety risk level** for an autonomous vehicle or mobile robot from onboard sensor telemetry:
`0 = Safe`, `1 = Caution`, `2 = High Risk`. The project is a compact, reproducible ML pipeline
(synthetic data, leakage-free training, safety-focused evaluation) built with `numpy`, `pandas`,
`scikit-learn` and `matplotlib`.

## The problem

In collision avoidance the two error types are not equal. A **false alarm** (flagging a safe moment as risky)
costs a needless slow-down; a **missed High Risk moment** can cost a collision. RoboSafe-ML therefore treats
**High Risk recall** as the headline metric, then tunes the decision threshold to trade a few extra false alarms
for fewer dangerous misses.

## Results at a glance

Held-out test set: 588 rows from 13 episodes the model never saw. Model: HistGradientBoosting.

| Metric (test) | Default (argmax) | Tuned (P(High Risk) ≥ 0.08) |
|---|---|---|
| Macro F1 | 0.857 | **0.884** |
| **High Risk recall** | 0.713 | **0.862** |
| High Risk precision | 0.969 | 0.915 |
| High Risk missed (false negatives) | 25 | **12** |
| High Risk predicted *Safe* (worst case) | 9 | **2** |
| False alarms (non-High predicted High) | 2 | 7 |

![Confusion matrices](reports/figures/confusion_matrix.png)

Numbers come from seed 42 with scikit-learn 1.9; they can shift slightly with other library versions.
The full breakdown is in [`reports/evaluation_report.md`](reports/evaluation_report.md).

## Dataset and feature engineering

`robosafe.generate_data` simulates **~3,000 rows across 61 driving/navigation episodes** (0.2 s timestep) with a
small kinematic model: cruising, following a lead vehicle, **sudden cut-ins**, **sharp turns**, and narrow corridors,
plus lead-vehicle emergency braking and transient side intrusions.

- **Realistic sensing.** Labels come from the *true* simulated state, but the model only sees *noisy measurements*:
  Gaussian noise on every channel, front-sensor dropouts (a missed return reads max range) and ~0.5% missing
  values. Labels are therefore not a deterministic function of the features.
- **Class balance:** 58% Safe, 32% Caution, 10% High Risk.
- **Raw features:** front/left/right distance, speed, steering angle, yaw rate, distance closing rate.
- **Engineered safety features** (`features.py`, shared by training and any future inference code):

| Feature | Definition |
|---|---|
| `time_to_collision_s` | `front_distance / closing_rate` when closing faster than 0.1 m/s, otherwise capped at 30 s |
| `lateral_clearance_min` | smaller of left/right clearance |
| `braking_margin_m` | `front_distance - speed² / (2 · 5 m/s²)`; negative means braking alone cannot avoid the obstacle |
| `lateral_accel_mps2` | `speed × yaw_rate` (rad/s), a rollover/skid proxy for sharp turns |

### Anti-leakage: split by episode

Consecutive timesteps within an episode are almost identical, so a random row-level split would put near-duplicates
in both train and test and inflate every score. Training uses two `GroupShuffleSplit` passes keyed on `episode_id`
(~60/20/20 of episodes for train/val/test). A guard asserts that no episode appears in two splits, the tests
verify it, and `evaluate` recomputes the same split and refuses to run if it does not match what training recorded.
`scenario`, `episode_id`, `step` and `timestamp_s` are metadata and never model inputs.

## Model comparison (validation set)

All three are scikit-learn `Pipeline`s (median imputation where needed; HistGradientBoosting handles NaN natively).
The winner is chosen on validation macro-F1 and scored on test exactly once.

| Model | Macro F1 | Balanced acc. | High Risk recall |
|---|---|---|---|
| Logistic Regression (baseline) | 0.677 | 0.705 | 0.658 |
| Random Forest | 0.832 | 0.816 | 0.608 |
| **HistGradientBoosting** | **0.912** | **0.904** | **0.848** |

Tree ensembles beat the linear baseline by a wide margin, most likely because the risk rules are threshold-and-OR logic
(`TTC < x` **or** `clearance < y` **or** ...), which a linear model cannot express.

## Threshold tuning

The default decision (argmax over class probabilities) is tuned for overall accuracy, not safety. On the
**validation** split, `evaluate` sweeps the High Risk probability threshold from 0.05 to 0.95 and picks the one that
**maximises High Risk recall subject to High Risk precision ≥ 0.50** (the midpoint of the best-recall plateau, which
is more stable than its edge). Unconstrained minimisation of false negatives would simply flag everything.

Chosen threshold **0.08**: validation recall 0.962 at precision 0.809. On the untouched test set this lifts
High Risk recall from 71.3% to 86.2%, cuts High Risk → Safe errors from 9 to 2 and macro-F1 from 0.857 to 0.884, at the price
of 5 more false alarms. Change the precision floor with `--min-precision`.

## Key error analysis findings

Automated analysis of the default model on the test set (details and top-10 case table in the report):

1. **Dangerous errors are under-estimates.** Of 87 High Risk rows, 25 were missed: 16 predicted Caution, 9 Safe.
   The tuned threshold recovers 13 of them.
2. **Misses cluster at decision boundaries.** Episode 5 (cruise) sat at 0.32–0.39 m lateral clearance, right on the
   0.35 m High Risk cutoff, and was scored Caution. Episode 12 (sharp turn) had lateral acceleration of 4.2–5.9 m/s²,
   just above the 4 m/s² cutoff, and was scored Safe. Only 5 of 36 training episodes are sharp turns, so this region
   is thinly covered. Together these two episodes account for 13 of the 25 misses.
3. **Near-stationary obstacles are ambiguous.** Episode 40 (cut-in) has an obstacle 3.2 m ahead while the ego moves at
   only ~0.6–1.0 m/s. The label is High Risk only if the vehicle is still moving (> 0.5 m/s), a cutoff that speed-sensor
   noise blurs, so some of these errors are close to irreducible.
4. **Missed rows look "calmer" on the model's main signals:** lower speed (median 6.4 vs 10.3 m/s) and capped
   TTC (30 s vs 6.5 s), and more of them contain a missing sensor value (12% vs 4.6% of all test rows).
5. **Most misses are not borderline:** only 28% received P(High Risk) ≥ 0.20, so threshold tuning helps but cannot
   fix coverage gaps; more training episodes of rare scenarios would.

Permutation importance (validation) is dominated by `time_to_collision_s`, `braking_margin_m`, `front_distance_m` and
`lateral_clearance_min`; `distance_closing_rate_mps` adds almost nothing on its own because TTC already encodes it.

![Feature importance](reports/figures/feature_importance.png)

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/nadanael144/RoboSafe-ML.git && cd RoboSafe-ML
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m robosafe.generate_data    # -> data/telemetry.csv
python -m robosafe.train            # -> models/best_model.joblib, reports/training_metrics.json
python -m robosafe.evaluate         # -> reports/metrics.json, reports/evaluation_report.md, reports/figures/*.png
pytest                              # unit tests
```

Useful options: `--n-rows`, `--seed` (generate); `--select-by` (train); `--min-precision`, `--top-n`, `--report-dir` (evaluate).
CI (`.github/workflows/ci.yml`) runs `pytest` plus a generate → train → evaluate smoke test on Python 3.10 and 3.12.

## Project layout

```
src/robosafe/
  schema.py         column definitions + data validation
  features.py       engineered safety features (TTC, clearance, braking margin, lateral accel)
  generate_data.py  synthetic telemetry generator       (python -m robosafe.generate_data)
  train.py          episode-grouped splits, model comparison, model selection
  evaluate.py       metrics, threshold tuning, error analysis, figures, report
tests/              schema, leakage, training, evaluation and report tests
reports/            committed results from the seed-42 run (metrics, report, figures)
.github/workflows/  CI
```

## Limitations and next steps

- **Synthetic data.** Labels follow a known rule set, so scores show the pipeline works, not real-world performance.
- **Small splits.** Validation and test hold 12 and 13 episodes, so the threshold and the gains are noisy; repeat with
  several seeds or grouped cross-validation before trusting small differences.
- **Single-frame model.** It sees one timestep, so it cannot recognise a front-sensor dropout or a trend. Rolling-window
  features (e.g. TTC change over the last 1 s) are the obvious next step.
- **Calibration.** Probabilities are uncalibrated; calibrate before treating P(High Risk) as a probability.
