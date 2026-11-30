"""Threshold and cost-sensitive lending-policy calculations (pure functions).

Convention: an applicant is flagged as HIGH RISK (declined) when its model score
is >= threshold, and approved otherwise. With TARGET = 1 meaning payment
difficulties:

- false negative (FN): approved applicant who had payment difficulties
- false positive (FP): declined applicant who did not

Costs are relative cost units supplied by the user (e.g. 10:1), not monetary
losses. Scores are uncalibrated model scores, not default probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)


@dataclass(frozen=True)
class ThresholdOutcome:
    threshold: float
    n: int
    high_risk: int
    low_risk: int
    tp: int | None = None
    fp: int | None = None
    tn: int | None = None
    fn: int | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    false_positive_rate: float | None = None

    # Converts this threshold result into a plain dictionary.
    # Used to build one table row per threshold in threshold_sweep().
    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


# Checks scores are finite numbers and that labels, if given, are 0/1 and the same length.
# Returns them as clean NumPy arrays; raises ValueError on bad input.
def _validate(scores: np.ndarray, y_true: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinite values")
    if y_true is None:
        return scores, None
    y = np.asarray(y_true)
    if y.shape != scores.shape:
        raise ValueError("y_true and scores must have the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    return scores, y.astype(int)


# Labels each applicant 1 (high risk, declined) if its score is at or above the threshold, else 0.
# This is the decision rule used throughout the Risk Policy Simulator.
def classify(scores: np.ndarray, threshold: float) -> np.ndarray:
    """1 = high risk (declined), 0 = low risk (approved)."""
    return (np.asarray(scores, dtype=float) >= threshold).astype(int)


# Divides two numbers but returns 0 instead of crashing when the denominator is 0.
# Prevents errors in precision/recall when a threshold flags nobody or everybody.
def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


# Counts declined and approved applicants at one threshold, plus TP/FP/TN/FN when labels exist.
# Also returns precision, recall, F1 and false-alarm rate for the simulator to display.
def threshold_outcome(scores: np.ndarray, threshold: float, y_true: np.ndarray | None = None) -> ThresholdOutcome:
    """Counts at one threshold, plus confusion-matrix metrics when labels are given."""
    scores, y = _validate(scores, y_true)
    flagged = classify(scores, threshold)
    high = int(flagged.sum())
    base = {"threshold": float(threshold), "n": int(scores.size), "high_risk": high, "low_risk": int(scores.size - high)}
    if y is None:
        return ThresholdOutcome(**base)
    tp = int(((flagged == 1) & (y == 1)).sum())
    fp = int(((flagged == 1) & (y == 0)).sum())
    tn = int(((flagged == 0) & (y == 0)).sum())
    fn = int(((flagged == 0) & (y == 1)).sum())
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    return ThresholdOutcome(**base, tp=tp, fp=fp, tn=tn, fn=fn, precision=precision, recall=recall, f1=f1,
                            false_positive_rate=_safe_ratio(fp, fp + tn))


# Calculates a policy's total cost: missed defaults x FN cost + wrongly declined x FP cost.
# Costs are illustrative relative units (e.g. 10:1), not real money; negative costs are rejected.
def policy_cost(fn: int, fp: int, cost_fn: float, cost_fp: float) -> float:
    """Total relative cost of a policy: FN x cost_fn + FP x cost_fp."""
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("costs must be non-negative")
    return float(fn * cost_fn + fp * cost_fp)


# Evaluates every threshold from 0.00 to 1.00 and records counts, metrics and relative cost.
# Returns a table used for the cost and recall/precision charts and to find the cheapest threshold.
def threshold_sweep(
    scores: np.ndarray,
    y_true: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """One row per threshold with confusion counts, metrics and relative cost."""
    scores, y = _validate(scores, y_true)
    rows = []
    for threshold in thresholds:
        outcome = threshold_outcome(scores, float(threshold), y)
        row = outcome.as_dict()
        row["cost"] = policy_cost(outcome.fn, outcome.fp, cost_fn, cost_fp)
        row["cost_per_applicant"] = row["cost"] / outcome.n
        row["approval_rate"] = outcome.low_risk / outcome.n
        rows.append(row)
    return pd.DataFrame(rows)


# Finds the threshold with the lowest total cost in a threshold sweep.
# On ties it picks the higher threshold, which approves more applicants.
def optimal_threshold(sweep: pd.DataFrame) -> pd.Series:
    """Lowest-cost row; ties resolved towards the higher threshold (more approvals)."""
    best = sweep["cost"].min()
    return sweep[sweep["cost"] == best].sort_values("threshold").iloc[-1]


# Selects the cost-minimising decision threshold using out-of-fold training data.
# Ensures threshold tuning is performed strictly on cross-validated training predictions,
# keeping the held-out test set untouched for unbiased evaluation.
def select_cost_threshold(
    oof_scores: np.ndarray,
    y_train: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> float:
    """Cost-minimising threshold tuned strictly on out-of-fold cross-validation scores."""
    sweep = threshold_sweep(oof_scores, y_train, cost_fn, cost_fp, thresholds)
    best = optimal_threshold(sweep)
    return float(best["threshold"])


# Calculates the cost of two simple policies: approve everyone and decline everyone.
# Gives a baseline to judge whether a model-based threshold actually saves cost.
def reference_policies(y_true: np.ndarray, cost_fn: float, cost_fp: float) -> pd.DataFrame:
    """Approve-everyone and decline-everyone policies for comparison."""
    y = np.asarray(y_true).astype(int)
    positives, negatives = int(y.sum()), int((1 - y).sum())
    return pd.DataFrame([
        {"policy": "Approve everyone", "fn": positives, "fp": 0,
         "cost": policy_cost(positives, 0, cost_fn, cost_fp), "approval_rate": 1.0},
        {"policy": "Decline everyone", "fn": 0, "fp": negatives,
         "cost": policy_cost(0, negatives, cost_fn, cost_fp), "approval_rate": 0.0},
    ])


# Finds the cheapest threshold for several FN:FP cost ratios (from 1:1 up to 50:1).
# Shows how the best approval policy changes as missed defaults become more expensive.
def cost_ratio_sensitivity(
    scores: np.ndarray,
    y_true: np.ndarray,
    ratios: tuple[float, ...] = (1, 2, 5, 10, 20, 50),
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Cost-minimising threshold for several FN:FP cost ratios (FP cost fixed at 1)."""
    rows = []
    for ratio in ratios:
        best = optimal_threshold(threshold_sweep(scores, y_true, float(ratio), 1.0, thresholds))
        rows.append({
            "cost_ratio_fn_to_fp": f"{ratio:g}:1",
            "optimal_threshold": float(best["threshold"]),
            "approval_rate": float(best["approval_rate"]),
            "recall": float(best["recall"]),
            "precision": float(best["precision"]),
            "cost_per_applicant": float(best["cost_per_applicant"]),
        })
    return pd.DataFrame(rows)
