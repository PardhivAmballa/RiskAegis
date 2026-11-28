"""Focused tests for validation-only threshold selection."""

from __future__ import annotations

import numpy as np

from src.evaluate import _select_threshold_on_val


# Checks threshold selection picks the best validation F1 and the higher threshold on ties.
# With these four rows, 0.6 is the highest threshold that reaches the top F1 score.
def test_validation_threshold_maximizes_class_one_f1_and_prefers_higher_tie():
    y_val = np.array([0, 0, 1, 1])
    val_scores = np.array([0.1, 0.4, 0.6, 0.7])

    threshold = _select_threshold_on_val(y_val, val_scores)

    assert threshold == 0.6
