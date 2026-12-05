"""Train and compare risk classifiers with leakage-free, episode-grouped splits.

Usage::

    python -m robosafe.train --data data/telemetry.csv \
        --model-path models/best_model.joblib --metrics-path reports/training_metrics.json

Models are compared on the validation split; the winner (by ``--select-by``) is
evaluated once on the held-out test split and saved as a single sklearn Pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from robosafe.schema import FEATURE_COLUMNS, GROUP_COLUMN, RISK_LABELS, TARGET_COLUMN, validate_telemetry

logger = logging.getLogger(__name__)

LABELS: list[int] = sorted(RISK_LABELS)
SELECTION_METRICS = ("f1_macro", "balanced_accuracy", "accuracy", "recall_high_risk")


@dataclass(frozen=True)
class DataSplits:
    """Train / validation / test frames, disjoint by ``episode_id``."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_telemetry(path: Path) -> pd.DataFrame:
    """Read and validate the telemetry CSV."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m robosafe.generate_data` first.")
    df = pd.read_csv(path)
    validate_telemetry(df)
    return df


def assert_no_episode_overlap(splits: DataSplits) -> None:
    """Raise ``AssertionError`` if any episode appears in more than one split."""
    sets = {name: set(frame[GROUP_COLUMN]) for name, frame in vars(splits).items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sets[a] & sets[b]
            assert not shared, f"Episode leakage between {a} and {b}: {sorted(shared)[:5]}"


def split_by_episode(
    df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2, seed: int = 42
) -> DataSplits:
    """Split into train/val/test by ``episode_id`` using two ``GroupShuffleSplit`` passes.

    ``test_size`` and ``val_size`` are fractions of *episodes* (approximately of rows).
    """
    if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
        raise ValueError("Require 0 < test_size, val_size and test_size + val_size < 1.")

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, groups=df[GROUP_COLUMN]))
    trainval = df.iloc[trainval_idx]

    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size), random_state=seed)
    train_idx, val_idx = next(inner.split(trainval, groups=trainval[GROUP_COLUMN]))

    splits = DataSplits(
        train=trainval.iloc[train_idx].reset_index(drop=True),
        val=trainval.iloc[val_idx].reset_index(drop=True),
        test=df.iloc[test_idx].reset_index(drop=True),
    )
    assert_no_episode_overlap(splits)
    return splits


def build_pipelines(seed: int = 42) -> dict[str, Pipeline]:
    """Candidate models; the first entry is the baseline."""
    return {
        "logistic_regression": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                # HistGradientBoosting handles NaN natively, so no imputer is needed.
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def evaluate(pipeline: Pipeline, frame: pd.DataFrame) -> dict[str, Any]:
    """Compute classification metrics for ``pipeline`` on ``frame``."""
    y_true = frame[TARGET_COLUMN].to_numpy()
    y_pred = pipeline.predict(frame[FEATURE_COLUMNS])
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "recall_high_risk": float(recalls[LABELS.index(2)]),
        "recall_per_class": {RISK_LABELS[lab]: float(r) for lab, r in zip(LABELS, recalls)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "n_rows": int(len(frame)),
    }


def _split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame[TARGET_COLUMN].value_counts().reindex(LABELS, fill_value=0)
    return {
        "n_rows": int(len(frame)),
        "n_episodes": int(frame[GROUP_COLUMN].nunique()),
        "class_counts": {RISK_LABELS[lab]: int(counts[lab]) for lab in LABELS},
    }


def run_training(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.2,
    select_by: str = "f1_macro",
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit all candidates on train, pick the best on validation, score it on test."""
    if select_by not in SELECTION_METRICS:
        raise ValueError(f"select_by must be one of {SELECTION_METRICS}, got {select_by!r}")

    splits = split_by_episode(df, test_size=test_size, val_size=val_size, seed=seed)
    x_train, y_train = splits.train[FEATURE_COLUMNS], splits.train[TARGET_COLUMN]

    fitted: dict[str, Pipeline] = {}
    validation: dict[str, dict[str, Any]] = {}
    for name, pipe in build_pipelines(seed).items():
        pipe.fit(x_train, y_train)
        fitted[name] = pipe
        validation[name] = evaluate(pipe, splits.val)
        logger.info(
            "%-24s val f1_macro=%.3f  balanced_acc=%.3f  high_risk_recall=%.3f",
            name,
            validation[name]["f1_macro"],
            validation[name]["balanced_accuracy"],
            validation[name]["recall_high_risk"],
        )

    best_name = None
    for name, metrics in validation.items():  # strict '>' keeps the simpler model on ties
        if best_name is None or metrics[select_by] > validation[best_name][select_by]:
            best_name = name
    assert best_name is not None
    best = fitted[best_name]

    report: dict[str, Any] = {
        "best_model": best_name,
        "selection_metric": select_by,
        "seed": seed,
        "test_size": test_size,
        "val_size": val_size,
        "feature_columns": FEATURE_COLUMNS,
        "classes": {str(k): v for k, v in RISK_LABELS.items()},
        "splits": {
            "train": _split_summary(splits.train),
            "val": _split_summary(splits.val),
            "test": _split_summary(splits.test),
        },
        "validation_metrics": validation,
        "test_metrics_best_model": evaluate(best, splits.test),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    return best, report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m robosafe.train",
        description="Train and compare risk classifiers (episode-grouped splits).",
    )
    parser.add_argument("--data", type=Path, default=Path("data/telemetry.csv"))
    parser.add_argument("--model-path", type=Path, default=Path("models/best_model.joblib"))
    parser.add_argument("--metrics-path", type=Path, default=Path("reports/training_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of episodes for test.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Fraction of episodes for validation.")
    parser.add_argument("--select-by", choices=SELECTION_METRICS, default="f1_macro")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_arg_parser().parse_args(argv)

    df = load_telemetry(args.data)
    best, report = run_training(
        df, seed=args.seed, test_size=args.test_size, val_size=args.val_size, select_by=args.select_by
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, args.model_path)
    args.metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    test = report["test_metrics_best_model"]
    logger.info("Best model: %s (selected by validation %s)", report["best_model"], args.select_by)
    logger.info(
        "Test: accuracy=%.3f f1_macro=%.3f high_risk_recall=%.3f",
        test["accuracy"],
        test["f1_macro"],
        test["recall_high_risk"],
    )
    logger.info("Saved model -> %s ; metrics -> %s", args.model_path, args.metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
