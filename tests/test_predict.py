"""Inference tests for src/predict.py and the preprocessing refactor.

Most tests use the synthetic, test-only artifacts from conftest.py. The last test
uses the REAL saved artifacts and dataset and is skipped when they are absent.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.preprocessing import EMPLOYMENT_PLACEHOLDER, PROCESSED_DIR, PROJECT_ROOT, prepare_features
from src.feature_selection import SELECTED_FEATURES
from src.predict import ArtifactError, InputValidationError, RiskPredictor


# Test fixture: loads the test-only predictor once and shares it with every test in this file.
# Uses the synthetic artifacts built in conftest.py, never the real models.
@pytest.fixture(scope="module")
def predictor(synthetic_artifacts):
    return RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models)


# Test fixture: loads the synthetic applicant CSV once for all tests in this file.
# Used as the raw input that the predictor must score.
@pytest.fixture(scope="module")
def raw(synthetic_artifacts):
    return pd.read_csv(synthetic_artifacts.applicants_csv, low_memory=False)


# A copy of the old prepare_features code, kept only for comparison.
# Lets a test prove the refactored version produces exactly the same output.
def _original_prepare_features(data):
    """The pre-refactor implementation, kept verbatim for the equivalence test."""
    ids = data["SK_ID_CURR"].copy()
    target = data["TARGET"].astype("int8").copy()
    features = data.drop(columns=["SK_ID_CURR", "TARGET"]).copy()
    if "DAYS_EMPLOYED" in features:
        features["DAYS_EMPLOYED_IS_PLACEHOLDER"] = (
            features["DAYS_EMPLOYED"] == EMPLOYMENT_PLACEHOLDER
        ).astype("int8")
        features.loc[features["DAYS_EMPLOYED"] == EMPLOYMENT_PLACEHOLDER, "DAYS_EMPLOYED"] = np.nan
    return features, target, ids


# Checks the new prepare_features gives the same features, labels and IDs as the old code.
# Proves the inference refactor did not change training behaviour.
def test_prepare_features_unchanged_by_refactor(synthetic_artifacts):
    new = prepare_features(synthetic_artifacts.labelled)
    old = _original_prepare_features(synthetic_artifacts.labelled)
    pd.testing.assert_frame_equal(new[0], old[0])
    pd.testing.assert_series_equal(new[1], old[1])
    pd.testing.assert_series_equal(new[2], old[2])


# Checks the predictor finds exactly the model files present and lists the missing ones.
# Also checks it expects exactly the 80 selected application columns.
def test_model_discovery(predictor):
    assert [s.key for s in predictor.available_models()] == [
        "decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost",
        "decision_tree_pca", "xgboost_pca",
    ]
    assert len(predictor.input_columns) == len(SELECTED_FEATURES) == 80
    assert set(predictor.input_columns) == set(SELECTED_FEATURES)
    assert set(predictor.missing_artifacts()) == {
        "random_forest_pca.joblib", "adaboost_pca.joblib", "gradient_boosting_pca.joblib",
    }


# Checks a clear ArtifactError is raised when preprocessor.joblib is missing.
# The UI relies on this error to show its 'prediction unavailable' message.
def test_missing_preprocessor_raises(tmp_path):
    with pytest.raises(ArtifactError, match="preprocessor not found"):
        RiskPredictor(tmp_path, tmp_path)


# Checks an unreadable model file gives a clear ArtifactError instead of a crash.
# This is what users see after a library version mismatch.
def test_corrupt_model_raises_artifact_error(synthetic_artifacts, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "xgboost.joblib").write_bytes(b"not a pickle")
    corrupt = RiskPredictor(synthetic_artifacts.processed, models)
    with pytest.raises(ArtifactError, match="Could not load xgboost.joblib"):
        corrupt.load_model("xgboost")


# Checks the predictor's scores and labels match running the training pipeline by hand.
# Runs for every model, proving prediction uses exactly the same preprocessing.
@pytest.mark.parametrize(
    "key",
    ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost",
     "decision_tree_pca", "xgboost_pca"],
)
def test_predictions_equal_training_path(predictor, synthetic_artifacts, raw, key):
    preprocessor = joblib.load(synthetic_artifacts.processed / "preprocessor.joblib")
    matrix = sparse.csr_matrix(preprocessor.transform(prepare_features(synthetic_artifacts.labelled)[0]))
    if key.endswith("_pca"):
        matrix = joblib.load(synthetic_artifacts.models / "pca.joblib").transform(matrix.toarray())
    model = joblib.load(synthetic_artifacts.models / f"{key}.joblib")

    result = predictor.predict(raw, key)
    assert (result.table["status"] == "scored").all()
    np.testing.assert_allclose(result.table["default_risk_score"], model.predict_proba(matrix)[:, 1])
    # The synthetic project has no reports/evaluation_metadata.json, so the 0.5 fallback applies.
    assert predictor.threshold_for(key) == 0.5
    expected = (model.predict_proba(matrix)[:, 1] >= 0.5).astype(int)
    np.testing.assert_array_equal(result.table["predicted_class"].to_numpy(dtype=int), expected)


# Checks labels follow the cross-validation-selected threshold saved by evaluate.py.
# Copies the synthetic models next to a reports/ folder holding evaluation_metadata.json.
def test_predictions_use_selected_threshold(synthetic_artifacts, raw, tmp_path):
    import json
    import shutil

    models = tmp_path / "models"
    shutil.copytree(synthetic_artifacts.models, models)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "evaluation_metadata.json").write_text(json.dumps(
        {"pipeline_run_id": "test", "models": {"xgboost": {"selected_threshold": 0.73}}}
    ), encoding="utf-8")

    thresholded = RiskPredictor(synthetic_artifacts.processed, models)
    assert thresholded.threshold_for("xgboost") == 0.73
    assert thresholded.threshold_for("decision_tree") == 0.5  # missing entry -> fallback
    table = thresholded.predict(raw, "xgboost").table
    expected = (table["default_risk_score"] >= 0.73).astype(int)
    np.testing.assert_array_equal(table["predicted_class"].to_numpy(dtype=int), expected.to_numpy())


# Checks the analyses refuse thresholds that are missing or come from another pipeline run.
def test_load_selected_thresholds_requires_matching_run(tmp_path):
    import json

    from src.thresholds import load_selected_thresholds

    with pytest.raises(FileNotFoundError):
        load_selected_thresholds(tmp_path)
    (tmp_path / "evaluation_metadata.json").write_text(json.dumps(
        {"pipeline_run_id": "run-a", "models": {"xgboost": {"selected_threshold": 0.64}}}
    ), encoding="utf-8")
    assert load_selected_thresholds(tmp_path, "run-a") == {"xgboost": 0.64}
    with pytest.raises(ValueError):
        load_selected_thresholds(tmp_path, "run-b")


# Checks IDs are copied to the output and a TARGET column does not change the scores.
# Combines the traceability and the no-leakage checks.
def test_ids_carried_and_target_ignored(predictor, synthetic_artifacts, raw):
    plain = predictor.predict(raw, "xgboost")
    assert (plain.table["SK_ID_CURR"] == raw["SK_ID_CURR"]).all()
    with_target = predictor.predict(synthetic_artifacts.labelled, "xgboost")
    assert "TARGET" in with_target.report.dropped_columns
    np.testing.assert_allclose(with_target.table["default_risk_score"], plain.table["default_risk_score"])


# Checks a single applicant with only a few fields gets a valid score.
# Also checks the employment placeholder becomes a missing value plus a flag of 1.
def test_single_applicant_and_placeholder(predictor):
    result = predictor.predict_one(
        {"AMT_INCOME_TOTAL": 150000, "AMT_CREDIT": 500000, "EXT_SOURCE_2": 0.6,
         "DAYS_EMPLOYED": EMPLOYMENT_PLACEHOLDER, "CODE_GENDER": "F"},
        "gradient_boosting",
    )
    row = result.table.iloc[0]
    assert row["status"] == "scored" and 0.0 <= row["default_risk_score"] <= 1.0
    supplied = {"AMT_INCOME_TOTAL", "AMT_CREDIT", "EXT_SOURCE_2", "DAYS_EMPLOYED", "CODE_GENDER"}
    assert set(result.report.missing_columns) == set(SELECTED_FEATURES) - supplied  # 75 of 80

    features, _ = predictor.validate(pd.DataFrame([{"DAYS_EMPLOYED": EMPLOYMENT_PLACEHOLDER}]))
    assert np.isnan(features.loc[0, "DAYS_EMPLOYED"])
    assert features.loc[0, "DAYS_EMPLOYED_IS_PLACEHOLDER"] == 1


# Checks text, infinity and empty rows are rejected with reasons while good rows are scored.
# Also checks unseen categories and unknown columns are reported.
def test_invalid_rows_are_reported_not_guessed(predictor, raw):
    bad = raw.head(5).copy()
    bad["AMT_CREDIT"] = bad["AMT_CREDIT"].astype(object)
    bad.loc[1, "AMT_CREDIT"] = "abc"
    bad.loc[2, "AMT_INCOME_TOTAL"] = np.inf
    bad.loc[3, predictor.input_columns] = np.nan
    bad.loc[4, "CODE_GENDER"] = "UNKNOWN_LEVEL"
    bad["EXTRA_COL"] = 1

    result = predictor.predict(bad, "random_forest")
    table = result.table
    assert table["status"].tolist() == ["scored", "invalid", "invalid", "invalid", "scored"]
    assert "AMT_CREDIT" in table.loc[1, "issues"]
    assert "no feature values" in table.loc[3, "issues"]
    assert table.loc[[1, 2, 3], "default_risk_score"].isna().all()
    assert result.report.unseen_categories == {"CODE_GENDER": ["UNKNOWN_LEVEL"]}
    assert result.report.ignored_columns == ["EXTRA_COL"]


# Checks spaces around column names and blank cells are handled correctly.
# Also checks a CSV read entirely as text gives the same scores.
def test_padded_headers_blank_cells_and_text_csv(predictor, synthetic_artifacts, raw):
    padded = raw.head(3).rename(columns=lambda c: f" {c} ")
    padded[" AMT_ANNUITY "] = padded[" AMT_ANNUITY "].astype(object)
    padded.loc[0, " AMT_ANNUITY "] = "  "
    result = predictor.predict(padded, "xgboost")
    assert (result.table["status"] == "scored").all() and "SK_ID_CURR" in result.table

    as_text = pd.read_csv(synthetic_artifacts.applicants_csv, dtype=str)
    np.testing.assert_allclose(
        predictor.predict(as_text, "xgboost").table["default_risk_score"],
        predictor.predict(raw, "xgboost").table["default_risk_score"],
    )


# Checks files with no known columns, no rows or duplicate columns are rejected.
# Runs once for each of the three bad inputs.
@pytest.mark.parametrize(
    "frame",
    [pd.DataFrame({"foo": [1]}), pd.DataFrame({"AMT_CREDIT": []}),
     pd.DataFrame([[1.0, 2.0]], columns=["AMT_CREDIT", "AMT_CREDIT"])],
    ids=["no-recognised-columns", "empty", "duplicate-columns"],
)
def test_rejects_unusable_input(predictor, frame):
    with pytest.raises(InputValidationError):
        predictor.validate(frame)


# ------------------------------------------------------------- real artifacts
REAL_FILES = [
    PROCESSED_DIR / "preprocessor.joblib",
    PROCESSED_DIR / "X_test.npz",
    PROCESSED_DIR / "applicant_ids_test.npy",
    PROJECT_ROOT / "data" / "raw" / "application_train.csv",
]


# With the real data and models, checks predictions from raw rows match the saved test matrix.
# Skipped automatically when the real artifacts are not on this machine.
@pytest.mark.skipif(
    not all(p.exists() for p in REAL_FILES),
    reason="real artifacts/dataset not present (run the README pipeline first)",
)
def test_real_artifacts_reproduce_saved_test_matrix():
    """Raw application rows -> RiskPredictor must equal each saved model on the saved X_test rows."""
    n = 500
    predictor = RiskPredictor()
    specs = predictor.available_models()
    assert specs, "no real model files in models/"
    ids = np.load(PROCESSED_DIR / "applicant_ids_test.npy")[:n]
    x_test = sparse.load_npz(PROCESSED_DIR / "X_test.npz").tocsr()[:n]
    raw = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "application_train.csv", low_memory=False)
    rows = raw.set_index("SK_ID_CURR").loc[ids].reset_index()

    for spec in specs:
        model = predictor.load_model(spec.key)
        if spec.uses_pca:
            matrix = np.load(PROCESSED_DIR / "X_test_pca.npy", mmap_mode="r")[:n]
        else:
            matrix = x_test
        expected = model.predict_proba(matrix)[:, 1]
        got = predictor.predict(rows, spec.key).table["default_risk_score"].to_numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-8, err_msg=spec.key)
