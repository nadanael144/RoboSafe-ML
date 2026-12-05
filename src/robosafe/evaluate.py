"""Evaluate the saved model on the held-out test split.

Produces, under ``reports/``:

* ``metrics.json``            - all numbers (machine readable)
* ``evaluation_report.md``    - human-readable report
* ``figures/confusion_matrix.png`` and ``figures/feature_importance.png``

Steps: (1) macro-F1, per-class precision/recall/F1 and confusion matrix with
High Risk recall as the headline safety metric; (2) High Risk probability
threshold tuning on the *validation* split, compared with the default argmax
decision on the *test* split; (3) automated error analysis; (4) permutation
feature importance on the validation split.

Usage::

    python -m robosafe.evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from robosafe.schema import FEATURE_COLUMNS, GROUP_COLUMN, RISK_LABELS, TARGET_COLUMN
from robosafe.train import LABELS, DataSplits, load_telemetry, split_by_episode

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

SAFE: Final[int] = 0
HIGH_RISK: Final[int] = 2
DEFAULT_MIN_PRECISION: Final[float] = 0.50
THRESHOLD_GRID: Final[FloatArray] = np.round(np.linspace(0.05, 0.95, 91), 2)
#: Features whose sign only encodes direction (left/right); compared by magnitude.
SIGNED_FEATURES: Final[tuple[str, ...]] = ("steering_angle_deg", "yaw_rate_dps", "lateral_accel_mps2")
CASE_FEATURES: Final[tuple[str, ...]] = (
    "front_distance_m",
    "time_to_collision_s",
    "distance_closing_rate_mps",
    "speed_mps",
    "braking_margin_m",
    "lateral_clearance_min",
    "lateral_accel_mps2",
)


# --------------------------------------------------------------------------- helpers
def _num(value: Any, digits: int = 3) -> float | None:
    """Round a number for JSON output; NaN becomes ``None``."""
    v = float(value)
    return None if np.isnan(v) else round(v, digits)


def _name(label: int) -> str:
    return RISK_LABELS[int(label)]


# ------------------------------------------------------------------- core metrics
def class_metrics(y_true: IntArray, y_pred: IntArray) -> dict[str, Any]:
    """Macro F1, per-class precision/recall/F1, confusion matrix, High Risk summary."""
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    hi = LABELS.index(HIGH_RISK)
    safe = LABELS.index(SAFE)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": {
            _name(lab): {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, lab in enumerate(LABELS)
        },
        "confusion_matrix": cm.tolist(),
        "high_risk": {
            "recall": float(rec[hi]),
            "precision": float(prec[hi]),
            "f1": float(f1[hi]),
            "false_negatives": int(cm[hi].sum() - cm[hi, hi]),
            "missed_as_safe": int(cm[hi, safe]),
            "false_alarms": int(cm[:, hi].sum() - cm[hi, hi]),
        },
    }


def predict_with_threshold(proba: FloatArray, classes: Sequence[int], threshold: float) -> IntArray:
    """Predict High Risk when ``P(High Risk) >= threshold``; otherwise the likelier other class."""
    cls = np.asarray(classes, dtype=np.int64)
    hi = int(np.flatnonzero(cls == HIGH_RISK)[0])
    others = np.flatnonzero(cls != HIGH_RISK)
    pred = cls[others[np.argmax(proba[:, others], axis=1)]]
    return np.where(proba[:, hi] >= threshold, HIGH_RISK, pred).astype(np.int64)


# --------------------------------------------------------------- threshold tuning
@dataclass(frozen=True)
class ThresholdResult:
    """Outcome of High Risk threshold tuning on a validation split."""

    threshold: float
    constraint_satisfied: bool
    min_precision: float
    curve: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        chosen = next(row for row in self.curve if row["threshold"] == self.threshold)
        return {
            "rule": (
                f"maximise High Risk recall subject to High Risk precision >= {self.min_precision:.2f} "
                "(midpoint of the best-recall plateau); fall back to max F2 if infeasible"
            ),
            "chosen_threshold": self.threshold,
            "constraint_satisfied": self.constraint_satisfied,
            "min_precision": self.min_precision,
            "validation_at_chosen_threshold": chosen,
            "validation_curve": self.curve,
        }


def tune_high_risk_threshold(
    y_true: IntArray,
    proba: FloatArray,
    classes: Sequence[int],
    min_precision: float = DEFAULT_MIN_PRECISION,
    grid: FloatArray | None = None,
) -> ThresholdResult:
    """Pick the High Risk probability threshold that minimises false negatives.

    Lowering the threshold can only increase recall, so unconstrained
    minimisation of false negatives would flag everything. We therefore
    maximise recall subject to a precision floor. Among thresholds tied on
    best recall we take the one closest to the plateau's median (more robust
    than its edge on a small validation set). If no threshold meets the floor,
    fall back to the best F2 score (recall-weighted).
    """
    grid = THRESHOLD_GRID if grid is None else grid
    cls = np.asarray(classes)
    p_high = proba[:, int(np.flatnonzero(cls == HIGH_RISK)[0])]
    is_high = np.asarray(y_true) == HIGH_RISK
    n_high = int(is_high.sum())

    curve: list[dict[str, float]] = []
    for t in grid:
        flagged = p_high >= t
        tp = int(np.sum(flagged & is_high))
        fp = int(np.sum(flagged & ~is_high))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / n_high if n_high else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f2 = 5 * precision * recall / (4 * precision + recall) if (4 * precision + recall) else 0.0
        curve.append(
            {
                "threshold": float(t),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "f2": f2,
                "false_negatives": float(n_high - tp),
                "false_positives": float(fp),
                "flagged": float(tp + fp),
            }
        )

    feasible = [r for r in curve if r["flagged"] > 0 and r["precision"] >= min_precision]
    if feasible:
        best_recall = max(r["recall"] for r in feasible)
        tied = [r["threshold"] for r in feasible if abs(r["recall"] - best_recall) < 1e-12]
        mid = float(np.median(tied))
        threshold = min(tied, key=lambda t: abs(t - mid))
        satisfied = True
    else:
        threshold = max(curve, key=lambda r: (r["f2"], r["threshold"]))["threshold"]
        satisfied = False
    return ThresholdResult(threshold=float(threshold), constraint_satisfied=satisfied, min_precision=min_precision, curve=curve)


# ---------------------------------------------------------------- error analysis
def analyze_errors(
    frame: pd.DataFrame,
    proba: FloatArray,
    y_pred: IntArray,
    classes: Sequence[int],
    top_n: int = 10,
    y_pred_alt: IntArray | None = None,
) -> dict[str, Any]:
    """Structured error analysis of ``y_pred`` on ``frame`` (test split).

    Misclassifications are ranked by how *dangerous* the under-estimate is
    (true risk minus predicted risk), then by the probability the model put on
    its wrong answer, so High Risk -> Safe cases come first.
    """
    cls = list(int(c) for c in classes)
    y_true = frame[TARGET_COLUMN].to_numpy(dtype=np.int64)
    p_high = proba[:, cls.index(HIGH_RISK)]
    wrong = y_pred != y_true

    # Error types.
    type_counts: dict[str, int] = {}
    for t, p in zip(y_true[wrong], y_pred[wrong]):
        key = f"{_name(t)} -> {_name(p)}"
        type_counts[key] = type_counts.get(key, 0) + 1
    error_types = [{"type": k, "count": v} for k, v in sorted(type_counts.items(), key=lambda kv: -kv[1])]

    # High Risk outcomes.
    is_high = y_true == HIGH_RISK
    caught = is_high & (y_pred == HIGH_RISK)
    missed = is_high & (y_pred != HIGH_RISK)

    # By scenario.
    by_scenario = []
    for scen, idx in frame.groupby("scenario").groups.items():
        pos = frame.index.get_indexer(idx)
        by_scenario.append(
            {
                "scenario": str(scen),
                "rows": int(len(pos)),
                "errors": int(wrong[pos].sum()),
                "error_rate": float(wrong[pos].mean()),
                "high_risk_rows": int(is_high[pos].sum()),
                "high_risk_missed": int(missed[pos].sum()),
            }
        )
    by_scenario.sort(key=lambda r: (-r["high_risk_missed"], -r["error_rate"]))

    # Top misclassified cases.
    cols = [GROUP_COLUMN, "step", "scenario"]
    idx_wrong = np.flatnonzero(wrong)
    gap = (y_true - y_pred)[idx_wrong]
    wrong_conf = np.array([proba[i, cls.index(int(y_pred[i]))] for i in idx_wrong])
    order = idx_wrong[np.lexsort((-wrong_conf, -gap))][:top_n]
    top_cases = []
    for i in order:
        row = frame.iloc[i]
        case: dict[str, Any] = {c: (str(row[c]) if c == "scenario" else int(row[c])) for c in cols}
        case.update(
            {
                "true": _name(y_true[i]),
                "predicted": _name(y_pred[i]),
                "p_high_risk": _num(p_high[i]),
                **{f: _num(row[f]) for f in CASE_FEATURES},
            }
        )
        top_cases.append(case)

    # Feature patterns: missed vs correctly caught High Risk rows.
    patterns: list[dict[str, Any]] = []
    if missed.sum() >= 2 and caught.sum() >= 2:
        for feat in FEATURE_COLUMNS:
            m = frame.loc[missed, feat].dropna()
            c = frame.loc[caught, feat].dropna()
            if feat in SIGNED_FEATURES:
                m, c = m.abs(), c.abs()
            if len(m) < 2 or len(c) < 2:
                continue
            pooled = float(np.sqrt((m.var(ddof=1) + c.var(ddof=1)) / 2))
            if pooled < 1e-9:
                continue
            patterns.append(
                {
                    "feature": f"abs({feat})" if feat in SIGNED_FEATURES else feat,
                    "median_missed": _num(m.median()),
                    "median_caught": _num(c.median()),
                    "standardized_diff": round(float((m.mean() - c.mean()) / pooled), 2),
                }
            )
        patterns.sort(key=lambda r: -abs(r["standardized_diff"]))
        patterns = patterns[:5]

    missed_by_episode = [
        {GROUP_COLUMN: int(ep), "missed": int(n), "high_risk_rows": int(is_high[(frame[GROUP_COLUMN] == ep).to_numpy()].sum())}
        for ep, n in frame.loc[missed, GROUP_COLUMN].value_counts().head(5).items()
    ]

    any_nan = frame[FEATURE_COLUMNS].isna().any(axis=1).to_numpy()
    profile = {
        "any_missing_value_rate_missed": _num(any_nan[missed].mean()) if missed.any() else None,
        "any_missing_value_rate_caught": _num(any_nan[caught].mean()) if caught.any() else None,
        "any_missing_value_rate_all_rows": _num(any_nan.mean()),
        "mean_p_high_risk_missed": _num(p_high[missed].mean()) if missed.any() else None,
        "mean_p_high_risk_caught": _num(p_high[caught].mean()) if caught.any() else None,
        "share_missed_with_p_high_risk_ge_0_2": _num((p_high[missed] >= 0.2).mean()) if missed.any() else None,
    }

    recovered = None
    if y_pred_alt is not None:
        recovered = {
            "missed_by_default": int(missed.sum()),
            "recovered_by_alternative": int((missed & (y_pred_alt == HIGH_RISK)).sum()),
        }

    return {
        "n_errors": int(wrong.sum()),
        "error_rate": float(wrong.mean()),
        "error_types": error_types,
        "high_risk": {
            "n_true": int(is_high.sum()),
            "caught": int(caught.sum()),
            "missed": int(missed.sum()),
            "missed_as_safe": int((is_high & (y_pred == SAFE)).sum()),
        },
        "by_scenario": by_scenario,
        "missed_by_episode": missed_by_episode,
        "top_cases": top_cases,
        "feature_patterns": patterns,
        "missed_high_risk_profile": profile,
        "recovered_by_tuned_threshold": recovered,
    }


# ------------------------------------------------------------- feature importance
def compute_feature_importance(
    model: Pipeline, frame: pd.DataFrame, seed: int = 42, n_repeats: int = 10
) -> list[dict[str, Any]]:
    """Permutation importance (drop in macro-F1 when a feature is shuffled), sorted descending."""
    result = permutation_importance(
        model,
        frame[FEATURE_COLUMNS],
        frame[TARGET_COLUMN],
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=seed,
    )
    rows = [
        {
            "feature": feat,
            "importance_mean": round(float(result.importances_mean[i]), 4),
            "importance_std": round(float(result.importances_std[i]), 4),
        }
        for i, feat in enumerate(FEATURE_COLUMNS)
    ]
    return sorted(rows, key=lambda r: -r["importance_mean"])


# --------------------------------------------------------------- orchestration
def _predict_proba(model: Pipeline, frame: pd.DataFrame) -> FloatArray:
    return np.asarray(model.predict_proba(frame[FEATURE_COLUMNS]), dtype=float)


def run_evaluation(
    model: Pipeline,
    splits: DataSplits,
    seed: int = 42,
    min_precision: float = DEFAULT_MIN_PRECISION,
    top_n: int = 10,
    n_repeats: int = 10,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run the full evaluation and return a JSON-serialisable metrics dict."""
    classes = [int(c) for c in model.classes_]
    if classes != LABELS:
        raise ValueError(f"Model classes {classes} do not match expected labels {LABELS}.")

    val_proba, test_proba = _predict_proba(model, splits.val), _predict_proba(model, splits.test)
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=np.int64)

    tuning = tune_high_risk_threshold(y_val, val_proba, classes, min_precision=min_precision)
    pred_default = np.asarray(model.predict(splits.test[FEATURE_COLUMNS]), dtype=np.int64)
    pred_tuned = predict_with_threshold(test_proba, classes, tuning.threshold)

    default_m = class_metrics(y_test, pred_default)
    tuned_m = class_metrics(y_test, pred_tuned)

    return {
        "model": model_name or type(model.steps[-1][1]).__name__,
        "seed": seed,
        "splits": {
            name: {"n_rows": int(len(f)), "n_episodes": int(f[GROUP_COLUMN].nunique())}
            for name, f in (("train", splits.train), ("val", splits.val), ("test", splits.test))
        },
        "default": default_m,
        "tuned": {**tuned_m, "threshold": tuning.threshold},
        "threshold_tuning": tuning.to_dict(),
        "error_analysis": analyze_errors(
            splits.test, test_proba, pred_default, classes, top_n=top_n, y_pred_alt=pred_tuned
        ),
        "feature_importance": compute_feature_importance(model, splits.val, seed=seed, n_repeats=n_repeats),
    }


# --------------------------------------------------------------------- plotting
def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion_matrices(metrics: dict[str, Any], path: Path) -> None:
    """Side-by-side test confusion matrices (default vs tuned), High Risk row outlined."""
    from matplotlib.patches import Rectangle

    plt = _pyplot()
    names = [_name(lab) for lab in LABELS]
    hi = LABELS.index(HIGH_RISK)
    panels = [
        ("Default (argmax)", metrics["default"]["confusion_matrix"]),
        (f"Tuned (P(High Risk) \u2265 {metrics['tuned']['threshold']:.2f})", metrics["tuned"]["confusion_matrix"]),
    ]
    with plt.rc_context({"font.size": 11, "axes.titleweight": "bold"}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
        for ax, (title, cm_list) in zip(axes, panels):
            cm = np.asarray(cm_list)
            row_sum = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm, row_sum, out=np.zeros(cm.shape, dtype=float), where=row_sum > 0)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(
                        j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.55 else "#1a202c",
                    )
            ax.add_patch(Rectangle((-0.5, hi - 0.5), len(names), 1, fill=False, edgecolor="#c53030", linewidth=3))
            ax.set_xticks(range(len(names)), labels=names)
            ax.set_yticks(range(len(names)), labels=names)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(title)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.suptitle("RoboSafe-ML: test-set confusion matrix (rows normalised; red outline = High Risk)", y=1.0)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_feature_importance(metrics: dict[str, Any], path: Path) -> None:
    """Horizontal bar chart of permutation importance with +/- 1 std error bars."""
    plt = _pyplot()
    rows = sorted(metrics["feature_importance"], key=lambda r: r["importance_mean"])
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        ax.barh(
            [r["feature"] for r in rows],
            [r["importance_mean"] for r in rows],
            xerr=[r["importance_std"] for r in rows],
            color="#2b6cb0",
            ecolor="#4a5568",
            capsize=3,
        )
        ax.set_xlabel("Drop in validation macro-F1 when the feature is shuffled")
        ax.set_title(f"Permutation feature importance ({metrics['model']})", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)


# ----------------------------------------------------------------------- report
def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join("" if c is None else str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(v: float | None, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _cm_table(cm: list[list[int]]) -> str:
    names = [_name(lab) for lab in LABELS]
    rows = [[f"**True {names[i]}**", *cm[i]] for i in range(len(names))]
    return _md_table(["", *[f"Pred {n}" for n in names]], rows)


def _per_class_table(m: dict[str, Any]) -> str:
    rows = []
    for name, v in m["per_class"].items():
        label = f"**{name}**" if name == _name(HIGH_RISK) else name
        rows.append([label, _fmt(v["precision"]), _fmt(v["recall"]), _fmt(v["f1"]), v["support"]])
    return _md_table(["Class", "Precision", "Recall", "F1", "Support"], rows)


def build_insights(metrics: dict[str, Any]) -> list[str]:
    """Plain-language takeaways generated from the numbers."""
    d, t = metrics["default"]["high_risk"], metrics["tuned"]["high_risk"]
    ea = metrics["error_analysis"]
    hr = ea["high_risk"]
    out = [
        f"The default model catches {hr['caught']} of {hr['n_true']} High Risk test rows "
        f"(recall {d['recall']:.1%}); {hr['missed']} are missed, of which {hr['missed_as_safe']} are labelled Safe.",
        f"Tuning the High Risk threshold to {metrics['tuned']['threshold']:.2f} moves High Risk recall from "
        f"{d['recall']:.1%} to {t['recall']:.1%} and false negatives from {d['false_negatives']} to "
        f"{t['false_negatives']}, at the cost of false alarms going from {d['false_alarms']} to {t['false_alarms']} "
        f"(precision {d['precision']:.1%} -> {t['precision']:.1%}).",
    ]
    if ea["by_scenario"] and ea["by_scenario"][0]["high_risk_missed"] > 0:
        worst = ea["by_scenario"][0]
        out.append(
            f"The scenario with the most missed High Risk rows is '{worst['scenario']}' "
            f"({worst['high_risk_missed']} of {worst['high_risk_rows']} High Risk rows missed)."
        )
    if ea["missed_by_episode"] and hr["missed"]:
        top = ea["missed_by_episode"][0]
        out.append(
            f"Misses are clustered: episode {top[GROUP_COLUMN]} alone accounts for {top['missed']} of the "
            f"{hr['missed']} missed High Risk rows ({top['missed'] / hr['missed']:.0%})."
        )
    for p in ea["feature_patterns"][:3]:
        direction = "higher" if p["standardized_diff"] > 0 else "lower"
        out.append(
            f"Missed High Risk rows have {direction} `{p['feature']}` than caught ones "
            f"(median {_fmt(p['median_missed'], 2)} vs {_fmt(p['median_caught'], 2)}, "
            f"standardised difference {p['standardized_diff']:+.2f})."
        )
    prof = ea["missed_high_risk_profile"]
    if prof["share_missed_with_p_high_risk_ge_0_2"] is not None:
        share = prof["share_missed_with_p_high_risk_ge_0_2"]
        rec = ea["recovered_by_tuned_threshold"]
        recovered_txt = (
            f" The tuned threshold recovers {rec['recovered_by_alternative']} of the {rec['missed_by_default']} misses."
            if rec
            else ""
        )
        out.append(
            f"{share:.0%} of missed High Risk rows were borderline (P(High Risk) >= 0.20); the other "
            f"{1 - share:.0%} were scored below 0.20, so a threshold change alone cannot recover them.{recovered_txt}"
        )
    return out


def render_report(metrics: dict[str, Any]) -> str:
    """Render ``metrics`` (from :func:`run_evaluation`) as a Markdown report."""
    d, t = metrics["default"], metrics["tuned"]
    tuning = metrics["threshold_tuning"]
    ea = metrics["error_analysis"]
    sp = metrics["splits"]

    parts: list[str] = [
        "# RoboSafe-ML Evaluation Report",
        f"Model: `{metrics['model']}` | seed: {metrics['seed']} | "
        f"test: {sp['test']['n_rows']} rows / {sp['test']['n_episodes']} episodes "
        f"(validation: {sp['val']['n_rows']} / {sp['val']['n_episodes']}). "
        "Splits are disjoint by `episode_id`; the test set is used only for the numbers below.",
        "## 1. Headline: default vs tuned High Risk threshold (test set)",
    ]
    rows = [
        ["Macro F1", _fmt(d["macro_f1"]), _fmt(t["macro_f1"])],
        ["Accuracy", _fmt(d["accuracy"]), _fmt(t["accuracy"])],
        ["**High Risk recall**", f"**{_fmt(d['high_risk']['recall'])}**", f"**{_fmt(t['high_risk']['recall'])}**"],
        ["High Risk precision", _fmt(d["high_risk"]["precision"]), _fmt(t["high_risk"]["precision"])],
        ["High Risk F1", _fmt(d["high_risk"]["f1"]), _fmt(t["high_risk"]["f1"])],
        ["High Risk false negatives", d["high_risk"]["false_negatives"], t["high_risk"]["false_negatives"]],
        ["High Risk predicted Safe", d["high_risk"]["missed_as_safe"], t["high_risk"]["missed_as_safe"]],
        ["False alarms (non-High predicted High)", d["high_risk"]["false_alarms"], t["high_risk"]["false_alarms"]],
    ]
    parts.append(_md_table(["Metric", "Default (argmax)", f"Tuned (t = {t['threshold']:.2f})"], rows))
    parts.append("**Key takeaways**\n\n" + "\n".join(f"- {s}" for s in build_insights(metrics)))

    parts += [
        "## 2. Per-class metrics (test set)",
        "**Default (argmax)**\n\n" + _per_class_table(d),
        f"**Tuned (P(High Risk) >= {t['threshold']:.2f})**\n\n" + _per_class_table(t),
        "## 3. Confusion matrices (test set)",
        "Rows are true classes, columns are predictions.",
        "**Default**\n\n" + _cm_table(d["confusion_matrix"]),
        "**Tuned**\n\n" + _cm_table(t["confusion_matrix"]),
        "![Confusion matrix](figures/confusion_matrix.png)",
    ]

    chosen = tuning["validation_at_chosen_threshold"]
    curve = [r for r in tuning["validation_curve"] if round(r["threshold"] * 100) % 10 == 0 or r["threshold"] == tuning["chosen_threshold"]]
    status = "satisfied" if tuning["constraint_satisfied"] else "NOT satisfiable; fell back to max F2"
    parts += [
        "## 4. Threshold tuning (validation set)",
        f"Rule: {tuning['rule']}. Precision floor {status}. "
        f"Chosen threshold: **{tuning['chosen_threshold']:.2f}** "
        f"(validation recall {chosen['recall']:.3f}, precision {chosen['precision']:.3f}, "
        f"{int(chosen['false_negatives'])} false negatives, {int(chosen['false_positives'])} false positives).",
        _md_table(
            ["Threshold", "Precision", "Recall", "F2", "FN", "FP"],
            [
                [
                    f"**{r['threshold']:.2f}**" if r["threshold"] == tuning["chosen_threshold"] else f"{r['threshold']:.2f}",
                    _fmt(r["precision"]), _fmt(r["recall"]), _fmt(r["f2"]),
                    int(r["false_negatives"]), int(r["false_positives"]),
                ]
                for r in curve
            ],
        ),
        "_Caveat: the validation split is small (few episodes), so the optimal threshold is noisy; "
        "treat the test-set gain as indicative, not exact._",
    ]

    parts += [
        "## 5. Error analysis (default model, test set)",
        f"{ea['n_errors']} of {sp['test']['n_rows']} rows misclassified ({ea['error_rate']:.1%}).",
        "**Error types**\n\n" + _md_table(["True -> Predicted", "Count"], [[e["type"], e["count"]] for e in ea["error_types"]]),
        "**By scenario** (sorted by missed High Risk rows)\n\n"
        + _md_table(
            ["Scenario", "Rows", "Errors", "Error rate", "High Risk rows", "High Risk missed"],
            [
                [r["scenario"], r["rows"], r["errors"], f"{r['error_rate']:.1%}", r["high_risk_rows"], r["high_risk_missed"]]
                for r in ea["by_scenario"]
            ],
        ),
    ]
    if ea["feature_patterns"]:
        parts.append(
            "**Feature patterns: missed vs caught High Risk rows** (standardised mean difference)\n\n"
            + _md_table(
                ["Feature", "Median (missed)", "Median (caught)", "Std. diff"],
                [
                    [f"`{p['feature']}`", _fmt(p["median_missed"], 2), _fmt(p["median_caught"], 2), f"{p['standardized_diff']:+.2f}"]
                    for p in ea["feature_patterns"]
                ],
            )
        )
    else:
        parts.append("_Too few missed or caught High Risk rows to compare feature patterns._")
    if ea["missed_by_episode"]:
        parts.append(
            "**Episodes with the most missed High Risk rows**\n\n"
            + _md_table(
                ["Episode", "Missed", "High Risk rows"],
                [[e[GROUP_COLUMN], e["missed"], e["high_risk_rows"]] for e in ea["missed_by_episode"]],
            )
        )
    prof = ea["missed_high_risk_profile"]
    if prof["any_missing_value_rate_missed"] is not None:
        parts.append(
            f"Rows with any missing sensor value: {prof['any_missing_value_rate_missed']:.1%} of missed High Risk rows "
            f"vs {prof['any_missing_value_rate_all_rows']:.1%} of all test rows."
        )
    case_cols = ["episode", "step", "scenario", "true", "pred", "P(High)", "front m", "TTC s", "closing m/s", "speed m/s", "brake margin m", "lat clr m", "lat acc"]
    parts += [
        f"**Top {len(ea['top_cases'])} misclassified cases** (most dangerous under-estimates first)",
        _md_table(
            case_cols,
            [
                [
                    c[GROUP_COLUMN], c["step"], c["scenario"], c["true"], c["predicted"], _fmt(c["p_high_risk"], 2),
                    *[_fmt(c[f], 2) for f in CASE_FEATURES],
                ]
                for c in ea["top_cases"]
            ],
        ),
    ]

    parts += [
        "## 6. Feature importance (permutation, validation set)",
        _md_table(
            ["Feature", "Mean drop in macro-F1", "Std"],
            [[f"`{r['feature']}`", f"{r['importance_mean']:.4f}", f"{r['importance_std']:.4f}"] for r in metrics["feature_importance"]],
        ),
        "Correlated features (e.g. front distance, closing rate, TTC, braking margin) share importance, "
        "so individual bars understate how much the group matters.",
        "![Feature importance](figures/feature_importance.png)",
    ]
    return "\n\n".join(parts) + "\n"


def write_outputs(metrics: dict[str, Any], report_dir: Path) -> dict[str, Path]:
    """Write metrics.json, evaluation_report.md and both figures under ``report_dir``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": report_dir / "metrics.json",
        "report": report_dir / "evaluation_report.md",
        "confusion_matrix": report_dir / "figures" / "confusion_matrix.png",
        "feature_importance": report_dir / "figures" / "feature_importance.png",
    }
    paths["metrics"].write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paths["report"].write_text(render_report(metrics), encoding="utf-8")
    plot_confusion_matrices(metrics, paths["confusion_matrix"])
    plot_feature_importance(metrics, paths["feature_importance"])
    return paths


# -------------------------------------------------------------------------- CLI
def _load_training_report(path: Path) -> dict[str, Any]:
    if path.exists():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    logger.warning("%s not found; using default split settings (seed 42, 20%%/20%%).", path)
    return {}


def _check_split_consistency(splits: DataSplits, training_report: dict[str, Any]) -> None:
    """Fail loudly if the recomputed test split differs from the one used in training."""
    recorded = training_report.get("splits", {}).get("test")
    if recorded and (recorded["n_rows"] != len(splits.test) or recorded["n_episodes"] != splits.test[GROUP_COLUMN].nunique()):
        raise ValueError(
            "Recomputed test split does not match the one recorded during training "
            "(different data, seed or split sizes). Re-run `python -m robosafe.train` on this data."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m robosafe.evaluate",
        description="Evaluate the saved model: metrics, threshold tuning, error analysis, figures.",
    )
    parser.add_argument("--data", type=Path, default=Path("data/telemetry.csv"))
    parser.add_argument("--model-path", type=Path, default=Path("models/best_model.joblib"))
    parser.add_argument("--training-metrics", type=Path, default=Path("reports/training_metrics.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=None, help="Split seed (default: from training metrics, else 42).")
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--val-size", type=float, default=None)
    parser.add_argument("--min-precision", type=float, default=DEFAULT_MIN_PRECISION, help="High Risk precision floor for tuning.")
    parser.add_argument("--top-n", type=int, default=10, help="Misclassified cases to list.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Permutation importance repeats.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_arg_parser().parse_args(argv)

    if not args.model_path.exists():
        raise FileNotFoundError(f"{args.model_path} not found. Run `python -m robosafe.train` first.")
    model = joblib.load(args.model_path)

    training_report = _load_training_report(args.training_metrics)
    seed = args.seed if args.seed is not None else int(training_report.get("seed", 42))
    test_size = args.test_size if args.test_size is not None else float(training_report.get("test_size", 0.2))
    val_size = args.val_size if args.val_size is not None else float(training_report.get("val_size", 0.2))

    splits = split_by_episode(load_telemetry(args.data), test_size=test_size, val_size=val_size, seed=seed)
    _check_split_consistency(splits, training_report)

    metrics = run_evaluation(
        model,
        splits,
        seed=seed,
        min_precision=args.min_precision,
        top_n=args.top_n,
        n_repeats=args.n_repeats,
        model_name=training_report.get("best_model"),
    )
    paths = write_outputs(metrics, args.report_dir)

    d, t = metrics["default"]["high_risk"], metrics["tuned"]["high_risk"]
    logger.info("Model: %s | test macro-F1 (default) = %.3f", metrics["model"], metrics["default"]["macro_f1"])
    logger.info(
        "High Risk recall: default %.3f (FN=%d) -> tuned %.3f (FN=%d) at threshold %.2f",
        d["recall"], d["false_negatives"], t["recall"], t["false_negatives"], metrics["tuned"]["threshold"],
    )
    logger.info("Wrote %s", ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
