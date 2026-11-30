"""Threshold and cost calculations in src/policy.py, checked against hand-computed values.

Example: scores [0.1, 0.4, 0.6, 0.9, 0.35, 0.8], labels [0, 1, 0, 1, 0, 0].
At threshold 0.5 the flagged set is {0.6, 0.9, 0.8}: TP=1 (0.9), FP=2 (0.6, 0.8),
TN=2 (0.1, 0.35), FN=1 (0.4). With FN:FP = 10:1 the cost is 1*10 + 2*1 = 12.

Cost by threshold interval at 10:1 -> (0.35, 0.40] has FN=0, FP=2, cost 2 (minimum);
the tie-break picks the highest such grid threshold, 0.40.
At 1:1 -> (0.80, 0.90] has FN=1, FP=0, cost 1 (minimum) -> 0.90.
"""

import numpy as np
import pytest

from src import policy

SCORES = np.array([0.1, 0.4, 0.6, 0.9, 0.35, 0.8])
LABELS = np.array([0, 1, 0, 1, 0, 0])


# Checks counts, precision, recall, F1 and false-alarm rate at threshold 0.5 on the example.
# The expected values were worked out by hand in the module docstring.
def test_threshold_outcome_at_half():
    out = policy.threshold_outcome(SCORES, 0.5, LABELS)
    assert (out.high_risk, out.low_risk, out.n) == (3, 3, 6)
    assert (out.tp, out.fp, out.tn, out.fn) == (1, 2, 2, 1)
    assert out.precision == pytest.approx(1 / 3)
    assert out.recall == pytest.approx(0.5)
    assert out.f1 == pytest.approx(0.4)
    assert out.false_positive_rate == pytest.approx(0.5)


# Checks a score exactly equal to the threshold is classed as high risk.
# Confirms the '>=' decision rule.
def test_score_equal_to_threshold_is_flagged():
    assert policy.classify(SCORES, 0.6).tolist() == [0, 0, 1, 1, 0, 1]
    assert policy.threshold_outcome(SCORES, 0.6, LABELS).fp == 2


# Checks only high/low-risk counts are returned when no labels are given.
# Metrics such as precision stay empty because they need the true outcomes.
def test_unlabelled_counts_only():
    out = policy.threshold_outcome(SCORES, 0.5)
    assert (out.high_risk, out.low_risk) == (3, 3)
    assert out.tp is None and out.precision is None


# Checks thresholds 0 (decline all) and 1 (approve all) work without dividing by zero.
# Precision and F1 must be 0 when nobody is declined.
def test_extreme_thresholds_and_zero_division():
    decline_all = policy.threshold_outcome(SCORES, 0.0, LABELS)
    assert (decline_all.high_risk, decline_all.fn, decline_all.fp) == (6, 0, 4)
    approve_all = policy.threshold_outcome(SCORES, 1.0, LABELS)
    assert (approve_all.high_risk, approve_all.fn) == (0, 2)
    assert approve_all.precision == 0.0 and approve_all.f1 == 0.0


# Checks the cost formula on known numbers, e.g. 1 x 10 + 2 x 1 = 12.
# Also checks negative costs are rejected.
def test_policy_cost_known_values():
    assert policy.policy_cost(fn=1, fp=2, cost_fn=10, cost_fp=1) == 12
    assert policy.policy_cost(fn=0, fp=0, cost_fn=10, cost_fp=1) == 0
    with pytest.raises(ValueError):
        policy.policy_cost(1, 1, -1, 1)


# Checks the threshold sweep costs and that 0.40 is the cheapest threshold at 10:1.
# Matches the hand-worked cost intervals in the module docstring.
def test_sweep_and_optimal_threshold_10_to_1():
    sweep = policy.threshold_sweep(SCORES, LABELS, cost_fn=10, cost_fp=1)
    assert len(sweep) == 101
    at = sweep.set_index("threshold")["cost"]
    assert at[0.5] == 12 and at[0.0] == 4 and at[1.0] == 20 and at[0.7] == 11
    best = policy.optimal_threshold(sweep)
    assert best["threshold"] == pytest.approx(0.40)
    assert best["cost"] == 2
    assert best["cost_per_applicant"] == pytest.approx(2 / 6)
    assert best["approval_rate"] == pytest.approx(2 / 6)


# Checks the cheapest threshold is 0.90 at a 1:1 cost ratio but 0.40 at 10:1.
# Shows that expensive missed defaults push the threshold down.
def test_optimal_threshold_moves_with_cost_ratio():
    table = policy.cost_ratio_sensitivity(SCORES, LABELS, ratios=(1, 10)).set_index("cost_ratio_fn_to_fp")
    assert table.loc["1:1", "optimal_threshold"] == pytest.approx(0.90)
    assert table.loc["10:1", "optimal_threshold"] == pytest.approx(0.40)
    assert table.loc["10:1", "recall"] == 1.0


# Checks select_cost_threshold finds the cost-minimising threshold on training/OOF scores.
def test_select_cost_threshold():
    th_10 = policy.select_cost_threshold(SCORES, LABELS, cost_fn=10, cost_fp=1)
    assert th_10 == pytest.approx(0.40)
    th_1 = policy.select_cost_threshold(SCORES, LABELS, cost_fn=1, cost_fp=1)
    assert th_1 == pytest.approx(0.90)


# Checks the cost of approving everyone (20) and declining everyone (4) on the example.
# These baseline policies are shown in the simulator.
def test_reference_policies():
    refs = policy.reference_policies(LABELS, cost_fn=10, cost_fp=1).set_index("policy")
    assert refs.loc["Approve everyone", "cost"] == 20
    assert refs.loc["Decline everyone", "cost"] == 4


# Checks mismatched lengths, non-0/1 labels, NaN scores and empty input raise ValueError.
# Runs once for each kind of bad input.
@pytest.mark.parametrize(
    "scores, labels",
    [(SCORES, LABELS[:-1]), (SCORES, np.array([0, 1, 2, 0, 0, 0])), (np.array([0.1, np.nan]), None),
     (np.array([]), None)],
    ids=["length-mismatch", "non-binary-labels", "nan-score", "empty"],
)
def test_invalid_inputs_rejected(scores, labels):
    with pytest.raises(ValueError):
        policy.threshold_outcome(scores, 0.5, labels)
