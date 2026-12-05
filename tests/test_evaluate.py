"""Tests for evaluation outputs, threshold tuning and report generation (Milestone 2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from robosafe import evaluate, generate_data, train
from robosafe.generate_data import GeneratorConfig, generate_telemetry
from robosafe.schema import FEATURE_COLUMNS, TARGET_COLUMN

CLASSES = [0, 1, 2]


def _proba(p_high: list[float], p_mid: list[float]) -> np.ndarray:
    high, mid = np.asarray(p_high, dtype=float), np.asarray(p_mid, dtype=float)
    return np.column_stack([1.0 - high - mid, mid, high])


# Hand-built example: 4 High Risk rows, 3 Safe rows, 1 Caution row.
Y_TOY = np.array([2, 2, 2, 2, 0, 0, 0, 1])
P_TOY = _proba(
    p_high=[0.9, 0.6, 0.35, 0.2, 0.1, 0.3, 0.05, 0.15],
    p_mid=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.6],
)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Run generate -> train -> evaluate once through the real CLIs."""
    root = tmp_path_factory.mktemp("robosafe_eval")
    paths = {
        "data": root / "telemetry.csv",
        "model": root / "model.joblib",
        "train_metrics": root / "training_metrics.json",
        "report_dir": root / "reports",
    }
    assert generate_data.main(["--n-rows", "2400", "--seed", "11", "--output", str(paths["data"])]) == 0
    assert (
        train.main(
            ["--data", str(paths["data"]), "--model-path", str(paths["model"]),
             "--metrics-path", str(paths["train_metrics"]), "--seed", "11"]
        )
        == 0
    )
    assert evaluate.main(_eval_args(paths)) == 0
    return paths


def _eval_args(paths: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--data", str(paths["data"]), "--model-path", str(paths["model"]),
        "--training-metrics", str(paths["train_metrics"]), "--report-dir", str(paths["report_dir"]),
        "--n-repeats", "3", *extra,
    ]


# ---------------------------------------------------------------- core metrics
def test_class_metrics_known_values() -> None:
    m = evaluate.class_metrics(np.array([0, 1, 2, 2, 2, 0]), np.array([0, 1, 2, 0, 1, 0]))
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 1, 0], [1, 1, 1]]
    hr = m["high_risk"]
    assert abs(hr["recall"] - 1 / 3) < 1e-9
    assert hr["precision"] == 1.0
    assert (hr["false_negatives"], hr["missed_as_safe"], hr["false_alarms"]) == (2, 1, 0)
    assert abs(m["macro_f1"] - (0.8 + 2 / 3 + 0.5) / 3) < 1e-9
    assert set(m["per_class"]) == {"Safe", "Caution", "High Risk"}
    assert m["per_class"]["High Risk"]["support"] == 3


# ------------------------------------------------------------ threshold tuning
def test_predict_with_threshold_semantics() -> None:
    assert evaluate.predict_with_threshold(P_TOY, CLASSES, 0.5).tolist() == [2, 2, 0, 0, 0, 0, 0, 1]
    assert evaluate.predict_with_threshold(P_TOY, CLASSES, 0.15).tolist() == [2, 2, 2, 2, 0, 2, 0, 2]
    flagged = [int((evaluate.predict_with_threshold(P_TOY, CLASSES, t) == 2).sum()) for t in (0.1, 0.3, 0.5, 0.8)]
    assert flagged == sorted(flagged, reverse=True)  # raising the threshold never flags more rows


def test_tuning_maximises_recall_under_precision_floor() -> None:
    res = evaluate.tune_high_risk_threshold(Y_TOY, P_TOY, CLASSES, min_precision=0.75)
    chosen = next(r for r in res.curve if r["threshold"] == res.threshold)
    assert res.constraint_satisfied
    assert chosen["recall"] == 1.0 and chosen["precision"] >= 0.75
    assert 0.15 < res.threshold <= 0.20 + 1e-9  # inside the best-recall plateau (0.16-0.20)


def test_tuning_curve_is_monotonic_and_ties_resolve_to_plateau_midpoint() -> None:
    res = evaluate.tune_high_risk_threshold(Y_TOY, P_TOY, CLASSES, min_precision=0.75)
    recalls = [r["recall"] for r in res.curve]
    assert all(a >= b - 1e-12 for a, b in zip(recalls, recalls[1:]))  # recall falls as threshold rises
    assert abs(res.threshold - 0.18) < 1e-9


def test_tuning_falls_back_to_f2_when_floor_is_infeasible() -> None:
    y = np.array([2, 0])
    proba = _proba(p_high=[0.4, 0.9], p_mid=[0.0, 0.0])  # the Safe row outranks the High Risk row
    res = evaluate.tune_high_risk_threshold(y, proba, CLASSES, min_precision=0.9)
    assert not res.constraint_satisfied
    assert res.threshold <= 0.40 + 1e-9  # only thresholds that flag the High Risk row score > 0
    assert res.to_dict()["constraint_satisfied"] is False


# --------------------------------------------------------------- error analysis
def test_error_analysis_ranks_dangerous_errors_first() -> None:
    frame = generate_telemetry(GeneratorConfig(n_rows=600, seed=2))
    y_true = frame[TARGET_COLUMN].to_numpy(dtype=np.int64)
    i_high, i_caution, i_safe = (int(np.flatnonzero(y_true == k)[0]) for k in (2, 1, 0))
    y_pred = y_true.copy()
    y_pred[[i_high, i_caution, i_safe]] = [0, 0, 1]
    proba = np.full((len(frame), 3), 0.05)
    proba[np.arange(len(frame)), y_pred] = 0.9

    ea = evaluate.analyze_errors(frame, proba, y_pred, CLASSES, top_n=5, y_pred_alt=y_true)

    assert ea["n_errors"] == 3
    assert [(c["true"], c["predicted"]) for c in ea["top_cases"]] == [
        ("High Risk", "Safe"), ("Caution", "Safe"), ("Safe", "Caution"),
    ]
    assert ea["high_risk"]["missed"] == 1 and ea["high_risk"]["missed_as_safe"] == 1
    assert ea["recovered_by_tuned_threshold"] == {"missed_by_default": 1, "recovered_by_alternative": 1}
    assert {e["type"] for e in ea["error_types"]} == {"High Risk -> Safe", "Caution -> Safe", "Safe -> Caution"}


# ----------------------------------------------------------- end-to-end outputs
def test_outputs_exist_and_metrics_json_is_valid(artifacts: dict[str, Path]) -> None:
    rd = artifacts["report_dir"]
    for rel in ("metrics.json", "evaluation_report.md", "figures/confusion_matrix.png", "figures/feature_importance.png"):
        assert (rd / rel).stat().st_size > 0, rel
    for png in ("confusion_matrix.png", "feature_importance.png"):
        assert (rd / "figures" / png).read_bytes()[:4] == b"\x89PNG"

    text = (rd / "metrics.json").read_text(encoding="utf-8")
    assert "NaN" not in text  # strict, portable JSON
    m = json.loads(text)
    assert {"default", "tuned", "threshold_tuning", "error_analysis", "feature_importance", "splits"} <= set(m)
    for key in ("default", "tuned"):
        assert 0.0 <= m[key]["macro_f1"] <= 1.0
        assert m[key]["high_risk"]["recall"] == m[key]["per_class"]["High Risk"]["recall"]
        assert np.asarray(m[key]["confusion_matrix"]).sum() == m["splits"]["test"]["n_rows"]
    assert m["tuned"]["threshold"] in evaluate.THRESHOLD_GRID.tolist()
    assert m["tuned"]["threshold"] == m["threshold_tuning"]["chosen_threshold"]


def test_test_split_matches_training_and_importance_is_complete(artifacts: dict[str, Path]) -> None:
    m = json.loads((artifacts["report_dir"] / "metrics.json").read_text(encoding="utf-8"))
    tm = json.loads(artifacts["train_metrics"].read_text(encoding="utf-8"))
    assert m["splits"]["test"] == {k: tm["splits"]["test"][k] for k in ("n_rows", "n_episodes")}
    imp = m["feature_importance"]
    assert {r["feature"] for r in imp} == set(FEATURE_COLUMNS)
    means = [r["importance_mean"] for r in imp]
    assert means == sorted(means, reverse=True)


def test_report_contains_required_sections(artifacts: dict[str, Path]) -> None:
    report = (artifacts["report_dir"] / "evaluation_report.md").read_text(encoding="utf-8")
    for heading in ("## 1. Headline", "## 2. Per-class metrics", "## 3. Confusion matrices",
                    "## 4. Threshold tuning", "## 5. Error analysis", "## 6. Feature importance"):
        assert heading in report
    assert "High Risk recall" in report and "figures/confusion_matrix.png" in report
    assert "nan" not in report.lower().replace("finance", "")  # no leaked NaNs in tables


def test_render_report_is_pure_function_of_metrics(artifacts: dict[str, Path]) -> None:
    m = json.loads((artifacts["report_dir"] / "metrics.json").read_text(encoding="utf-8"))
    assert evaluate.render_report(m) == (artifacts["report_dir"] / "evaluation_report.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ CLI guards
def test_cli_rejects_mismatched_split_settings(artifacts: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="does not match"):
        evaluate.main(_eval_args(artifacts, "--test-size", "0.4"))


def test_cli_requires_trained_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train"):
        evaluate.main(["--model-path", str(tmp_path / "missing.joblib"), "--report-dir", str(tmp_path)])
