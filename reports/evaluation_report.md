# RoboSafe-ML Evaluation Report

Model: `hist_gradient_boosting` | seed: 42 | test: 588 rows / 13 episodes (validation: 633 / 12). Splits are disjoint by `episode_id`; the test set is used only for the numbers below.

## 1. Headline: default vs tuned High Risk threshold (test set)

| Metric | Default (argmax) | Tuned (t = 0.08) |
|---|---|---|
| Macro F1 | 0.857 | 0.884 |
| Accuracy | 0.883 | 0.898 |
| **High Risk recall** | **0.713** | **0.862** |
| High Risk precision | 0.969 | 0.915 |
| High Risk F1 | 0.821 | 0.888 |
| High Risk false negatives | 25 | 12 |
| High Risk predicted Safe | 9 | 2 |
| False alarms (non-High predicted High) | 2 | 7 |

**Key takeaways**

- The default model catches 62 of 87 High Risk test rows (recall 71.3%); 25 are missed, of which 9 are labelled Safe.
- Tuning the High Risk threshold to 0.08 moves High Risk recall from 71.3% to 86.2% and false negatives from 25 to 12, at the cost of false alarms going from 2 to 7 (precision 96.9% -> 91.5%).
- The scenario with the most missed High Risk rows is 'sharp_turn' (9 of 24 High Risk rows missed).
- Misses are clustered: episode 5 alone accounts for 7 of the 25 missed High Risk rows (28%).
- Missed High Risk rows have lower `speed_mps` than caught ones (median 6.38 vs 10.34, standardised difference -0.73).
- Missed High Risk rows have higher `time_to_collision_s` than caught ones (median 30.00 vs 6.49, standardised difference +0.55).
- Missed High Risk rows have higher `abs(steering_angle_deg)` than caught ones (median 1.22 vs 0.94, standardised difference +0.42).
- 28% of missed High Risk rows were borderline (P(High Risk) >= 0.20); the other 72% were scored below 0.20, so a threshold change alone cannot recover them. The tuned threshold recovers 13 of the 25 misses.

## 2. Per-class metrics (test set)

**Default (argmax)**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Safe | 0.885 | 0.969 | 0.925 | 326 |
| Caution | 0.844 | 0.806 | 0.825 | 175 |
| **High Risk** | 0.969 | 0.713 | 0.821 | 87 |

**Tuned (P(High Risk) >= 0.08)**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Safe | 0.905 | 0.966 | 0.935 | 326 |
| Caution | 0.873 | 0.789 | 0.829 | 175 |
| **High Risk** | 0.915 | 0.862 | 0.888 | 87 |

## 3. Confusion matrices (test set)

Rows are true classes, columns are predictions.

**Default**

|  | Pred Safe | Pred Caution | Pred High Risk |
|---|---|---|---|
| **True Safe** | 316 | 10 | 0 |
| **True Caution** | 32 | 141 | 2 |
| **True High Risk** | 9 | 16 | 62 |

**Tuned**

|  | Pred Safe | Pred Caution | Pred High Risk |
|---|---|---|---|
| **True Safe** | 315 | 10 | 1 |
| **True Caution** | 31 | 138 | 6 |
| **True High Risk** | 2 | 10 | 75 |

![Confusion matrix](figures/confusion_matrix.png)

## 4. Threshold tuning (validation set)

Rule: maximise High Risk recall subject to High Risk precision >= 0.50 (midpoint of the best-recall plateau); fall back to max F2 if infeasible. Precision floor satisfied. Chosen threshold: **0.08** (validation recall 0.962, precision 0.809, 3 false negatives, 18 false positives).

| Threshold | Precision | Recall | F2 | FN | FP |
|---|---|---|---|---|---|
| **0.08** | 0.809 | 0.962 | 0.927 | 3 | 18 |
| 0.10 | 0.835 | 0.962 | 0.934 | 3 | 15 |
| 0.20 | 0.851 | 0.937 | 0.918 | 5 | 13 |
| 0.30 | 0.878 | 0.911 | 0.905 | 7 | 10 |
| 0.40 | 0.885 | 0.873 | 0.876 | 10 | 9 |
| 0.50 | 0.903 | 0.823 | 0.838 | 14 | 7 |
| 0.60 | 0.922 | 0.747 | 0.776 | 20 | 5 |
| 0.70 | 0.919 | 0.722 | 0.754 | 22 | 5 |
| 0.80 | 0.915 | 0.684 | 0.720 | 25 | 5 |
| 0.90 | 0.907 | 0.620 | 0.662 | 30 | 5 |

_Caveat: the validation split is small (few episodes), so the optimal threshold is noisy; treat the test-set gain as indicative, not exact._

## 5. Error analysis (default model, test set)

69 of 588 rows misclassified (11.7%).

**Error types**

| True -> Predicted | Count |
|---|---|
| Caution -> Safe | 32 |
| High Risk -> Caution | 16 |
| Safe -> Caution | 10 |
| High Risk -> Safe | 9 |
| Caution -> High Risk | 2 |

**By scenario** (sorted by missed High Risk rows)

| Scenario | Rows | Errors | Error rate | High Risk rows | High Risk missed |
|---|---|---|---|---|---|
| sharp_turn | 133 | 24 | 18.0% | 24 | 9 |
| cruise | 212 | 20 | 9.4% | 21 | 9 |
| cut_in | 103 | 10 | 9.7% | 16 | 5 |
| following | 140 | 15 | 10.7% | 26 | 2 |

**Feature patterns: missed vs caught High Risk rows** (standardised mean difference)

| Feature | Median (missed) | Median (caught) | Std. diff |
|---|---|---|---|
| `speed_mps` | 6.38 | 10.34 | -0.73 |
| `time_to_collision_s` | 30.00 | 6.49 | +0.55 |
| `abs(steering_angle_deg)` | 1.22 | 0.94 | +0.42 |
| `braking_margin_m` | 36.76 | 15.37 | +0.39 |
| `left_distance_m` | 2.05 | 2.05 | -0.37 |

**Episodes with the most missed High Risk rows**

| Episode | Missed | High Risk rows |
|---|---|---|
| 5 | 7 | 8 |
| 12 | 6 | 6 |
| 34 | 3 | 18 |
| 40 | 3 | 12 |
| 0 | 2 | 21 |

Rows with any missing sensor value: 12.0% of missed High Risk rows vs 4.6% of all test rows.

**Top 10 misclassified cases** (most dangerous under-estimates first)

| episode | step | scenario | true | pred | P(High) | front m | TTC s | closing m/s | speed m/s | brake margin m | lat clr m | lat acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 40 | cut_in | High Risk | Safe | 0.00 | 3.18 | 30.00 | -1.15 | 0.60 | 3.14 | 1.88 | 0.02 |
| 34 | 2 | sharp_turn | High Risk | Safe | 0.00 | 59.43 | 30.00 | 0.34 | 10.51 | 48.39 | 2.29 | 0.27 |
| 40 | 39 | cut_in | High Risk | Safe | 0.10 | 3.19 | 10.38 | 0.31 | 1.05 | 3.08 | 1.80 | 0.04 |
| 12 | 25 | sharp_turn | High Risk | Safe | 0.25 | 45.26 | 30.00 | 0.44 | 6.72 | 40.74 | 1.71 | -4.46 |
| 12 | 30 | sharp_turn | High Risk | Safe | 0.15 | 45.67 | 30.00 | -1.44 | 5.66 | 42.47 | 1.53 | -4.17 |
| 12 | 29 | sharp_turn | High Risk | Safe | 0.15 | 46.18 | 30.00 | -1.15 | 5.78 | 42.84 | 1.60 | -4.31 |
| 12 | 27 | sharp_turn | High Risk | Safe | 0.21 | 46.41 | 30.00 | -0.84 | 6.38 | 42.34 | 1.72 | -5.33 |
| 12 | 26 | sharp_turn | High Risk | Safe | 0.39 | 45.40 | 30.00 | -0.35 | 6.98 | 40.53 | 1.59 | -5.89 |
| 12 | 28 | sharp_turn | High Risk | Safe | 0.14 | 44.91 | 30.00 | -1.11 | 6.12 | 41.16 | 1.69 | -4.87 |
| 55 | 26 | following | Caution | Safe | 0.00 | 25.11 | 4.63 | 5.42 | 6.48 | 20.91 | 1.88 | -0.36 |

## 6. Feature importance (permutation, validation set)

| Feature | Mean drop in macro-F1 | Std |
|---|---|---|
| `time_to_collision_s` | 0.1780 | 0.0060 |
| `braking_margin_m` | 0.1760 | 0.0071 |
| `front_distance_m` | 0.1316 | 0.0078 |
| `lateral_clearance_min` | 0.1255 | 0.0102 |
| `speed_mps` | 0.0301 | 0.0067 |
| `lateral_accel_mps2` | 0.0193 | 0.0058 |
| `left_distance_m` | 0.0141 | 0.0034 |
| `yaw_rate_dps` | 0.0086 | 0.0027 |
| `steering_angle_deg` | 0.0082 | 0.0069 |
| `right_distance_m` | 0.0064 | 0.0048 |
| `distance_closing_rate_mps` | 0.0006 | 0.0047 |

Correlated features (e.g. front distance, closing rate, TTC, braking margin) share importance, so individual bars understate how much the group matters.

![Feature importance](figures/feature_importance.png)
