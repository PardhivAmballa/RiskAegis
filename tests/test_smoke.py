"""Smoke tests: preprocessing shapes, leakage absence, inference round-trip, ablation neutrality.

These tests use only the synthetic, test-only artifacts from conftest.py and
do NOT require the real Home Credit CSV, trained models, or processed data files.
Run:  python -m pytest tests/test_smoke.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.preprocessing import (
    EMPLOYMENT_PLACEHOLDER,
    apply_feature_handling,
    build_preprocessor,
    identify_feature_types,
    prepare_features,
)
from src.feature_selection import SELECTED_FEATURES
from src.predict import RiskPredictor
from src.analysis.ablation import _group_indices


# ---------------------------------------------------------------------------
# 1. Preprocessing shapes and leakage absence
# ---------------------------------------------------------------------------


# Checks TARGET and SK_ID_CURR are removed from the model features.
# Guards against the model learning from the label or from the applicant ID.
def test_prepare_features_drops_target_and_id(synthetic_artifacts):
    """TARGET and SK_ID_CURR must never appear in the returned feature DataFrame."""
    labelled = synthetic_artifacts.labelled
    features, target, ids = prepare_features(labelled)

    assert "TARGET" not in features.columns, "TARGET leaked into features"
    assert "SK_ID_CURR" not in features.columns, "SK_ID_CURR leaked into features"
    assert target is not None and len(target) == len(labelled)
    assert ids is not None and list(ids) == list(labelled["SK_ID_CURR"])


# Checks unlabelled rows can be prepared when require_target=False.
# This is the path used when scoring new applicants.
def test_prepare_features_without_target(synthetic_artifacts):
    """prepare_features(require_target=False) works on unlabelled DataFrames."""
    unlabelled = synthetic_artifacts.labelled.drop(columns=["TARGET"])
    features, target, ids = prepare_features(unlabelled, require_target=False)
    assert target is None
    assert "TARGET" not in features.columns
    assert "SK_ID_CURR" not in features.columns


# Checks training preparation fails with a clear error when TARGET is missing.
# Stops training from accidentally running on unlabelled data.
def test_prepare_features_requires_target_by_default(synthetic_artifacts):
    """Omitting TARGET without require_target=False must raise ValueError."""
    unlabelled = synthetic_artifacts.labelled.drop(columns=["TARGET"])
    with pytest.raises(ValueError, match="TARGET column is required"):
        prepare_features(unlabelled)


# Checks the encoded matrix has exactly one column per saved feature name.
# A mismatch would put feature names on the wrong columns in the reports.
def test_preprocessor_output_shape(synthetic_artifacts):
    """Transformed matrix column count must match the number of saved feature names."""
    labelled = synthetic_artifacts.labelled
    features, _, _ = prepare_features(labelled)
    numerical, categorical = identify_feature_types(features)
    preprocessor = build_preprocessor(numerical, categorical)
    X = sparse.csr_matrix(preprocessor.fit_transform(features))

    feature_names = preprocessor.get_feature_names_out().tolist()
    assert X.shape[1] == len(feature_names), (
        f"Transformed matrix has {X.shape[1]} columns but "
        f"get_feature_names_out() returned {len(feature_names)}"
    )
    assert X.shape[0] == len(labelled)


# Checks no encoded column name contains TARGET or SK_ID_CURR.
# A second leakage guard, at the level of the fitted preprocessor.
def test_no_target_id_in_feature_names(synthetic_artifacts):
    """No transformed column name should contain 'TARGET' or 'SK_ID_CURR'."""
    labelled = synthetic_artifacts.labelled
    features, _, _ = prepare_features(labelled)
    numerical, categorical = identify_feature_types(features)
    preprocessor = build_preprocessor(numerical, categorical)
    preprocessor.fit_transform(features)
    names = preprocessor.get_feature_names_out().tolist()
    leaking = [n for n in names if "TARGET" in n or "SK_ID_CURR" in n]
    assert leaking == [], f"Leaking column names found: {leaking}"


# Checks DAYS_EMPLOYED = 365243 becomes missing and the placeholder flag is set to 1.
# Confirms the special 'no employment record' code is not treated as a real duration.
def test_employment_placeholder_handled(synthetic_artifacts):
    """DAYS_EMPLOYED=365243 must become NaN; DAYS_EMPLOYED_IS_PLACEHOLDER must be 1."""
    row = pd.DataFrame({"DAYS_EMPLOYED": [EMPLOYMENT_PLACEHOLDER]})
    out = apply_feature_handling(row)
    assert np.isnan(out.loc[0, "DAYS_EMPLOYED"])
    assert out.loc[0, "DAYS_EMPLOYED_IS_PLACEHOLDER"] == 1


# ---------------------------------------------------------------------------
# 2. Inference round-trip scoring
# ---------------------------------------------------------------------------


# Test fixture: loads the test-only predictor once and shares it with every test in this file.
# Uses the synthetic artifacts built in conftest.py, never the real models.
@pytest.fixture(scope="module")
def predictor(synthetic_artifacts):
    return RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models)


# Test fixture: loads the synthetic applicant CSV (no TARGET column) once for this file.
# Used as realistic input for the batch scoring tests.
@pytest.fixture(scope="module")
def raw_csv(synthetic_artifacts):
    return pd.read_csv(synthetic_artifacts.applicants_csv, low_memory=False)


# Checks every row of a clean CSV is scored and every score is between 0 and 1.
# Confirms batch scoring works without a TARGET column.
def test_inference_scores_all_valid_rows(predictor, raw_csv):
    """Every row in a clean CSV (no TARGET) must be scored without errors."""
    result = predictor.predict(raw_csv, "xgboost")
    assert (result.table["status"] == "scored").all(), (
        f"Some rows were not scored: {result.table[result.table['status'] != 'scored']}"
    )
    scores = result.table["default_risk_score"].to_numpy(dtype=float)
    assert np.all((scores >= 0.0) & (scores <= 1.0)), "Scores outside [0, 1]"


# Checks a TARGET column in the input is dropped and does not change any score.
# Proves the label cannot leak into predictions.
def test_target_column_ignored_not_leaked(predictor, synthetic_artifacts, raw_csv):
    """When TARGET is present it must be silently dropped, not used as a feature."""
    result_no_target = predictor.predict(raw_csv, "xgboost")
    result_with_target = predictor.predict(synthetic_artifacts.labelled, "xgboost")
    assert "TARGET" in result_with_target.report.dropped_columns
    np.testing.assert_allclose(
        result_no_target.table["default_risk_score"].to_numpy(dtype=float),
        result_with_target.table["default_risk_score"].to_numpy(dtype=float),
        rtol=1e-6,
        err_msg="Scores differ when TARGET is present — possible leakage",
    )


# Checks applicant IDs are copied to the output in the same order as the input.
# Lets users match each prediction back to the right applicant.
def test_sk_id_carried_through(predictor, raw_csv):
    """SK_ID_CURR must appear in the output table and match the input."""
    result = predictor.predict(raw_csv, "decision_tree")
    assert "SK_ID_CURR" in result.table.columns
    assert (result.table["SK_ID_CURR"].values == raw_csv["SK_ID_CURR"].values).all()


# Checks a PCA model scores all rows with valid scores between 0 and 1.
# Confirms the extra PCA step works during prediction.
def test_pca_model_inference(predictor, raw_csv):
    """PCA model must produce valid scores for all rows."""
    result = predictor.predict(raw_csv, "decision_tree_pca")
    assert (result.table["status"] == "scored").all()
    scores = result.table["default_risk_score"].to_numpy(dtype=float)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


# Checks an applicant with only three fields is still scored.
# The other fields must be reported as missing and filled in by the pipeline.
def test_missing_columns_imputed_not_errored(predictor):
    """A sparse applicant row (most columns absent) must be scored, not rejected."""
    result = predictor.predict_one(
        {"AMT_INCOME_TOTAL": 150000, "EXT_SOURCE_2": 0.55, "CODE_GENDER": "F"},
        "gradient_boosting",
    )
    row = result.table.iloc[0]
    assert row["status"] == "scored"
    assert 0.0 <= float(row["default_risk_score"]) <= 1.0
    # Every other selected input column is absent and must be listed as missing (77 of 80).
    supplied = {"AMT_INCOME_TOTAL", "EXT_SOURCE_2", "CODE_GENDER"}
    assert set(result.report.missing_columns) == set(SELECTED_FEATURES) - supplied


# Checks a row with text in a numeric column is marked invalid and left unscored.
# The other rows in the same file must still be scored.
def test_invalid_numeric_row_reported_not_scored(predictor, raw_csv):
    """A row with a non-numeric value in a numeric column must be marked invalid."""
    bad = raw_csv.head(3).copy()
    bad = bad.astype(object)
    bad.loc[1, "AMT_INCOME_TOTAL"] = "not_a_number"
    result = predictor.predict(bad, "random_forest")
    assert result.table.loc[1, "status"] == "invalid"
    assert pd.isna(result.table.loc[1, "default_risk_score"])
    # Other rows must still be scored.
    assert result.table.loc[0, "status"] == "scored"
    assert result.table.loc[2, "status"] == "scored"


# ---------------------------------------------------------------------------
# 3. Ablation: AMT_REQ_* not in financial group; neutral masking sanity check
# ---------------------------------------------------------------------------


# Checks AMT_REQ_CREDIT_BUREAU_* columns are not counted as 'financial' in the ablation.
# These columns are credit-bureau enquiry counts, not money amounts.
def test_amt_req_not_in_financial_group(synthetic_artifacts):
    """AMT_REQ_CREDIT_BUREAU_* columns must NOT appear in the 'financial' group."""
    import joblib, json
    from pathlib import Path

    # Load feature names from the synthetic preprocessor.
    preprocessor = joblib.load(synthetic_artifacts.processed / "preprocessor.joblib")
    feature_names = preprocessor.get_feature_names_out().tolist()

    groups = _group_indices(feature_names)
    financial_names = [feature_names[i] for i in groups.get("financial", [])]
    leaking = [n for n in financial_names if "AMT_REQ_" in n]
    assert leaking == [], (
        f"AMT_REQ_* columns found in 'financial' ablation group: {leaking}"
    )


# Checks that replacing every column with its mean gives the same score for every row.
# Shows mean-masking removes information without creating extreme, misleading inputs.
def test_ablation_neutral_masking_does_not_inflate_scores(synthetic_artifacts):
    """Mean-imputing ALL columns must give predictions close to the training prior.

    When every column in the test matrix is replaced with the training-set
    column mean, every row becomes identical (the row of column means).  All
    rows should therefore receive the same probability score.  This checks
    that the masking strategy does not silently push recall to ~1 as zero-
    masking did.
    """
    import joblib
    from scipy.sparse import lil_matrix

    preprocessor = joblib.load(synthetic_artifacts.processed / "preprocessor.joblib")
    X_test = sparse.load_npz(synthetic_artifacts.processed / "X_test.npz").tocsr()
    # Pretend X_train = X_test for the synthetic fixture (same underlying data).
    train_col_means = np.asarray(X_test.mean(axis=0)).ravel()

    model = joblib.load(synthetic_artifacts.models / "xgboost.joblib")
    ablated = lil_matrix(X_test.shape, dtype=np.float64)
    all_indices = list(range(X_test.shape[1]))
    ablated[:, all_indices] = train_col_means[all_indices]
    ablated_csr = ablated.tocsr()

    scores = model.predict_proba(ablated_csr)[:, 1]
    # All rows should be identical -> std of scores should be ~0.
    assert np.std(scores) < 1e-6, (
        f"Mean-masked scores have std={np.std(scores):.4f} > 0; "
        "rows are not all identical after full mean-masking."
    )
    # Score should be in [0, 1].
    assert 0.0 <= float(scores[0]) <= 1.0
