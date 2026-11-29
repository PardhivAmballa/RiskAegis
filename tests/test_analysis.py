"""Focused guards for explanation sampling and error-analysis edge cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from src.analysis.error_analysis import _false_negative_overlap, _segments
from src.analysis import explainability
from src.analysis.explainability import _explanation_scale, _stratified_indices


# Checks that SHAP sample selection is repeatable and keeps both classes.
# Also checks each model family reports the correct SHAP output scale.
def test_explanation_background_sampling_is_reproducible_and_stratified():
    labels = np.array([0] * 90 + [1] * 10)
    first = _stratified_indices(labels, 20, 42)
    second = _stratified_indices(labels, 20, 42)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 20
    assert set(labels[first]) == {0, 1}
    assert _explanation_scale("xgboost_pca") == "raw margin (log-odds)"
    assert _explanation_scale("random_forest") == "class-1 probability"


# Checks that a sample too small to contain both classes is rejected.
# Prevents a stratified sample from silently losing the default class.
def test_explanation_sampling_rejects_impossible_stratified_size():
    with pytest.raises(ValueError, match="at least the number of target classes"):
        _stratified_indices(np.array([0, 1, 0, 1]), 1, 42)


# Checks rows with no category or two categories are labelled unknown or ambiguous.
# Ensures error analysis never gives a row a made-up category.
def test_segment_categories_keep_unknown_and_tied_rows_explicit():
    names = [
        "categorical__CODE_GENDER_F",
        "categorical__CODE_GENDER_M",
        "categorical__CODE_GENDER_XNA",
    ]
    matrix = sparse.csr_matrix(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    labels = _segments(matrix, names)["CODE_GENDER"].tolist()

    assert labels == ["__unknown__", "__ambiguous__", "XNA"]


# Checks the shared and model-only missed-default counts on a tiny example.
# Also checks the Jaccard overlap is calculated correctly (1/3).
def test_false_negative_overlap_reports_intersections_and_differences():
    overlaps = _false_negative_overlap(
        {
            "model_a": np.array([True, False, True, False]),
            "model_b": np.array([True, True, False, False]),
        }
    )

    assert len(overlaps) == 1
    row = overlaps.iloc[0]
    assert row["shared_missed_defaults"] == 1
    assert row["missed_only_by_a"] == 1
    assert row["missed_only_by_b"] == 1
    assert row["jaccard_overlap"] == pytest.approx(1 / 3)


# Checks the PDP/ICE helper saves a non-empty plot file.
# Uses a small decision tree so the test runs quickly.
def test_pdp_ice_helper_saves_probability_plot(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    samples = rng.normal(size=(40, 2))
    labels = (samples[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(samples, labels)
    monkeypatch.setattr(explainability, "OUTPUT", tmp_path)

    filename = explainability._save_pdp_ice(
        model,
        "decision_tree",
        samples,
        ["numerical__EXT_SOURCE_2", "numerical__EXT_SOURCE_3"],
        random_state=42,
    )

    assert (tmp_path / filename).stat().st_size > 0


# Checks Tree SHAP returns one value per explained row and feature.
# Uses a separate background sample, as the real explainability script does.
def test_tree_shap_uses_training_background():
    rng = np.random.default_rng(42)
    training = rng.normal(size=(80, 3))
    labels = (training[:, 0] + training[:, 1] > 0).astype(int)
    model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(training, labels)

    values = explainability._compute_shap(
        model, "decision_tree", training[:20], training[20:30]
    )

    assert values.shape == (10, 3)


# Checks Permutation SHAP for AdaBoost returns class-1 values that add up to the model output.
# AdaBoost has no Tree SHAP support, so this model-agnostic method is tested separately.
def test_adaboost_permutation_shap_is_additive():
    rng = np.random.default_rng(42)
    training = rng.normal(size=(50, 3))
    labels = (training[:, 0] > 0).astype(int)
    model = AdaBoostClassifier(n_estimators=5, random_state=42).fit(training, labels)
    diagnostics: dict = {}

    values = explainability._compute_shap(
        model, "adaboost", training[:20], training[20:25], diagnostics
    )

    assert values.shape == (5, 3)
    assert np.abs(values).max() <= 1.0  # class-1 probability scale
    assert diagnostics["max_additivity_gap"] <= explainability.ADDITIVITY_TOLERANCE


# ---------------------------------------------------------------- baseline XGBoost: sparse input

# Trains a small XGBoost model on sparse rows where an *absent* feature 0 signals class 1, so
# reading absent entries as dense 0.0 (instead of missing) changes its predictions.
def _sparse_xgboost():
    from xgboost import XGBClassifier

    rng = np.random.default_rng(7)
    n, columns = 600, 4
    present = rng.random((n, columns)) < 0.5
    values = np.where(present, rng.uniform(0.2, 1.0, (n, columns)) * rng.choice([-1, 1], (n, columns)), 0.0)
    X = sparse.csr_matrix(values)  # absent entries are not stored
    y = (~present[:, 0]).astype(int)
    y[rng.random(n) < 0.05] ^= 1
    model = XGBClassifier(n_estimators=20, max_depth=3, learning_rate=0.3, random_state=7).fit(X, y)
    return model, X


# Checks the explanation input reproduces the evaluated (sparse) predictions exactly, while the
# old zero-filled dense input does not; scikit-learn models keep their plain dense input.
def test_xgboost_explanation_input_reproduces_sparse_predictions():
    model, X = _sparse_xgboost()
    evaluated = model.predict_proba(X)[:, 1]
    zero_dense = model.predict_proba(X.toarray())[:, 1]
    assert np.abs(evaluated - zero_dense).max() > 0.2  # the case this fix is about

    explained_input = explainability._baseline_input("xgboost", X)
    assert np.isnan(explained_input).sum() == X.shape[0] * X.shape[1] - X.nnz  # absent -> missing
    np.testing.assert_array_equal(model.predict_proba(explained_input)[:, 1], evaluated)
    np.testing.assert_array_equal(explainability._baseline_input("random_forest", X), X.toarray())


# Checks XGBoost Tree SHAP adds up to the log-odds of the sparse-input prediction, and that
# zero-filled dense input is rejected because it explains a different prediction.
def test_xgboost_tree_shap_reconstructs_sparse_input_predictions():
    model, X = _sparse_xgboost()
    rows, background = X[:40], X[100:150]
    diagnostics: dict = {}
    values = explainability._compute_shap(
        model, "xgboost",
        explainability._baseline_input("xgboost", background),
        explainability._baseline_input("xgboost", rows),
        diagnostics,
        evaluated_input=rows,
    )
    assert values.shape == (40, 4)
    assert diagnostics["max_additivity_gap"] <= explainability.XGBOOST_ADDITIVITY_TOLERANCE

    with pytest.raises(RuntimeError, match="sparse-input model output"):
        explainability._compute_shap(
            model, "xgboost", background.toarray(), rows.toarray(), evaluated_input=rows
        )


# Checks PDP/ICE for XGBoost equals ICE computed directly on the sparse matrix (only the plotted
# column changes; every other absent entry stays missing), including rows where dense input differs.
def test_xgboost_pdp_ice_uses_sparse_input_semantics(tmp_path, monkeypatch):
    from sklearn.inspection import partial_dependence

    model, X = _sparse_xgboost()
    rows = X[:60]
    assert np.abs(model.predict_proba(rows)[:, 1] - model.predict_proba(rows.toarray())[:, 1]).max() > 0.2
    explained_input = explainability._baseline_input("xgboost", rows)
    result = partial_dependence(model, explained_input, [1], kind="individual",
                                response_method="predict_proba", grid_resolution=6)
    sparse_ice = []
    for value in result["grid_values"][0]:
        edited = rows.tolil()
        edited[:, 1] = value
        sparse_ice.append(model.predict_proba(edited.tocsr())[:, 1])
    np.testing.assert_allclose(result["individual"][0], np.array(sparse_ice).T, rtol=0, atol=1e-7)

    monkeypatch.setattr(explainability, "OUTPUT", tmp_path)
    filename = explainability._save_pdp_ice(
        model, "xgboost", explained_input,
        ["numerical__EXT_SOURCE_2", "numerical__EXT_SOURCE_3", "other_a", "other_b"],
        random_state=42,
    )
    assert (tmp_path / filename).stat().st_size > 0
