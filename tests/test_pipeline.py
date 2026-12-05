"""Schema, leakage and end-to-end tests for RoboSafe-ML Milestone 1."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from robosafe import generate_data, train
from robosafe.generate_data import GeneratorConfig, generate_telemetry
from robosafe.schema import ALL_COLUMNS, FEATURE_COLUMNS, GROUP_COLUMN, RISK_LABELS, TARGET_COLUMN, validate_telemetry


@pytest.fixture(scope="module")
def telemetry() -> pd.DataFrame:
    return generate_telemetry(GeneratorConfig(n_rows=3000, seed=7))


# --------------------------------------------------------------------- schema
def test_schema_and_size(telemetry: pd.DataFrame) -> None:
    assert list(telemetry.columns) == ALL_COLUMNS
    assert len(telemetry) == 3000
    assert telemetry[GROUP_COLUMN].nunique() > 30  # multiple episodes
    validate_telemetry(telemetry)


def test_labels_and_value_ranges(telemetry: pd.DataFrame) -> None:
    assert set(telemetry[TARGET_COLUMN].unique()) == set(RISK_LABELS)  # all 3 classes present
    assert (telemetry[TARGET_COLUMN].value_counts(normalize=True) > 0.03).all()
    assert np.isfinite(telemetry[FEATURE_COLUMNS].dropna().to_numpy()).all()
    assert (telemetry["speed_mps"].dropna() >= 0).all()
    assert telemetry["time_to_collision_s"].dropna().between(0, 30).all()
    assert telemetry["front_distance_m"].dropna().between(0, 60).all()


def test_generation_is_reproducible() -> None:
    a = generate_telemetry(GeneratorConfig(n_rows=500, seed=1))
    b = generate_telemetry(GeneratorConfig(n_rows=500, seed=1))
    c = generate_telemetry(GeneratorConfig(n_rows=500, seed=2))
    pd.testing.assert_frame_equal(a, b)
    assert not a[FEATURE_COLUMNS].equals(c[FEATURE_COLUMNS])


def test_validation_rejects_bad_data(telemetry: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_telemetry(telemetry.drop(columns=["speed_mps"]))
    bad = telemetry.copy()
    bad.loc[0, TARGET_COLUMN] = 5
    with pytest.raises(ValueError, match="unexpected values"):
        validate_telemetry(bad)


# -------------------------------------------------------------------- leakage
def test_no_episode_leakage_across_splits(telemetry: pd.DataFrame) -> None:
    splits = train.split_by_episode(telemetry, test_size=0.2, val_size=0.2, seed=42)
    train_ids, val_ids, test_ids = (set(f[GROUP_COLUMN]) for f in (splits.train, splits.val, splits.test))

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(splits.train) + len(splits.val) + len(splits.test) == len(telemetry)
    assert min(len(splits.train), len(splits.val), len(splits.test)) > 0
    assert train_ids | val_ids | test_ids == set(telemetry[GROUP_COLUMN])


def test_leakage_guard_detects_overlap(telemetry: pd.DataFrame) -> None:
    splits = train.split_by_episode(telemetry, seed=0)
    leaky = train.DataSplits(train=splits.train, val=splits.train, test=splits.test)
    with pytest.raises(AssertionError, match="leakage"):
        train.assert_no_episode_overlap(leaky)


# ------------------------------------------------------------------ end-to-end
def test_end_to_end_cli(tmp_path: Path) -> None:
    data_path = tmp_path / "data" / "telemetry.csv"
    model_path = tmp_path / "models" / "best_model.joblib"
    metrics_path = tmp_path / "reports" / "training_metrics.json"

    assert generate_data.main(["--n-rows", "1500", "--seed", "3", "--output", str(data_path)]) == 0
    assert data_path.exists()
    assert (
        train.main(
            [
                "--data", str(data_path),
                "--model-path", str(model_path),
                "--metrics-path", str(metrics_path),
                "--seed", "3",
            ]
        )
        == 0
    )

    # Metrics report.
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(report["validation_metrics"]) == {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert report["best_model"] in report["validation_metrics"]
    assert report["validation_metrics"][report["best_model"]]["f1_macro"] > 0.5  # >> 0.33 chance level
    for split in report["splits"].values():
        assert split["n_rows"] > 0

    # Saved model is loadable and predicts valid labels on raw (NaN-containing) features.
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    preds = model.predict(df[FEATURE_COLUMNS])
    assert len(preds) == len(df)
    assert set(np.unique(preds)) <= set(RISK_LABELS)


def test_run_training_rejects_unknown_selection_metric(telemetry: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="select_by"):
        train.run_training(telemetry, select_by="nonsense")
