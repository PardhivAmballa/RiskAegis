"""Local (per-applicant) explanations, on the synthetic test-only artifacts."""

import numpy as np
import pandas as pd
import pytest

from src.local_explain import (
    ExplanationUnavailable,
    explain_applicant,
    load_descriptions,
    raw_feature_of,
    unavailable_reason,
)
from src.predict import RiskPredictor

APPLICANT = pd.DataFrame([{"AMT_CREDIT": 500000, "EXT_SOURCE_2": 0.3, "CODE_GENDER": "M", "DAYS_EMPLOYED": 365243}])


# Test fixture: loads the test-only predictor once and shares it with every test in this file.
# Uses the synthetic artifacts built in conftest.py, never the real models.
@pytest.fixture(scope="module")
def predictor(synthetic_artifacts):
    return RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models)


# Checks the SHAP values add up to the model's real output for each tree model.
# Also checks the scale is probability for forests and log-odds for boosting models.
@pytest.mark.parametrize("model_key, scale", [
    ("decision_tree", "probability"), ("random_forest", "probability"),
    ("gradient_boosting", "log-odds"), ("xgboost", "log-odds"),
])
def test_tree_shap_reproduces_model_output(predictor, model_key, scale):
    explanation = explain_applicant(predictor, model_key, APPLICANT)
    assert explanation.scale == scale
    total = explanation.base_value + explanation.contributions["contribution"].sum()
    assert total == pytest.approx(explanation.output_value, abs=1e-3)
    expected_score = predictor.predict(APPLICANT, model_key).table.loc[0, "default_risk_score"]
    assert explanation.score == pytest.approx(expected_score)
    if scale == "log-odds":
        assert explanation.output_value == pytest.approx(np.log(expected_score / (1 - expected_score)), abs=1e-6)


# Checks XGBoost is explained on the same sparse input the predictor scores.
# XGBoost reads absent sparse entries as missing but dense zeros as 0.0, so densifying the row
# changes its prediction; the explanation must reproduce the predictor's (sparse) score anyway.
def test_xgboost_explanation_matches_predictor_where_dense_input_differs(predictor, synthetic_artifacts):
    model = predictor.load_model("xgboost")
    applicants = synthetic_artifacts.labelled.drop(columns=["TARGET"]).head(120)
    features, _ = predictor.validate(applicants)
    matrix = predictor.transform(features)
    sparse_scores = model.predict_proba(matrix)[:, 1]
    dense_scores = model.predict_proba(matrix.toarray())[:, 1]
    differing = np.flatnonzero(np.abs(sparse_scores - dense_scores) > 1e-6)
    if differing.size == 0:
        pytest.skip("this XGBoost build scores dense and sparse rows identically for these applicants")
    for position in differing[:5]:
        row = applicants.iloc[[position]].reset_index(drop=True)
        explanation = explain_applicant(predictor, "xgboost", row)
        expected = predictor.predict(row, "xgboost").table.loc[0, "default_risk_score"]
        assert explanation.score == pytest.approx(expected, abs=1e-9)
        assert explanation.base_value + explanation.contributions["contribution"].sum() == pytest.approx(
            np.log(expected / (1 - expected)), abs=1e-3)


# Checks contributions are grouped into the application fields and sorted by size.
# Also checks given values are shown and blank fields say 'not provided (imputed)'.
def test_contributions_grouped_to_raw_fields(predictor):
    contrib = explain_applicant(predictor, "xgboost", APPLICANT).contributions
    assert contrib["feature"].is_unique
    assert set(contrib["feature"]) <= set(predictor.input_columns)
    assert len(contrib) == len(predictor.input_columns)
    assert not contrib["feature"].str.contains("__").any()
    assert (contrib["contribution"].abs().diff().dropna() <= 1e-12).all()  # sorted by |contribution|
    values = contrib.set_index("feature")["applicant_value"]
    assert values["EXT_SOURCE_2"] == "0.3"
    assert values["AMT_INCOME_TOTAL"] == "not provided (imputed)"
    assert set(contrib["direction"]) <= {"raises risk", "lowers risk"}


# Checks AdaBoost and PCA models refuse a local explanation and give a clear reason.
# Prevents unreliable explanations from being shown.
@pytest.mark.parametrize("model_key, text", [("adaboost", "no exact Tree SHAP"), ("xgboost_pca", "principal components")])
def test_unsupported_models_explain_why(predictor, model_key, text):
    assert text in unavailable_reason(model_key)
    with pytest.raises(ExplanationUnavailable, match=text):
        explain_applicant(predictor, model_key, APPLICANT)


# Checks an applicant with an invalid numeric value is not explained.
# The error message must name the invalid value.
def test_invalid_applicant_not_explained(predictor):
    with pytest.raises(ExplanationUnavailable, match="invalid numeric"):
        explain_applicant(predictor, "xgboost", pd.DataFrame([{"AMT_CREDIT": "abc", "EXT_SOURCE_2": 0.5}]))


# Checks encoded column names map back to the correct application fields.
# Covers numbers, missing-value flags, the placeholder flag and one-hot categories.
def test_raw_feature_mapping():
    categorical = ["NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "CODE_GENDER"]
    assert raw_feature_of("numerical__AMT_CREDIT", categorical) == "AMT_CREDIT"
    assert raw_feature_of("numerical__missingindicator_EXT_SOURCE_1", categorical) == "EXT_SOURCE_1"
    assert raw_feature_of("numerical__DAYS_EMPLOYED_IS_PLACEHOLDER", categorical) == "DAYS_EMPLOYED"
    assert raw_feature_of("categorical__NAME_INCOME_TYPE_Commercial associate", categorical) == "NAME_INCOME_TYPE"
    assert raw_feature_of("categorical__CODE_GENDER___MISSING__", categorical) == "CODE_GENDER"


# Checks descriptions from the Home Credit file replace the built-in wording.
# Also checks the built-in list is used when the file is missing.
def test_descriptions_file_overrides_builtin(tmp_path):
    pd.DataFrame({"Table": ["application_{train|test}.csv"], "Row": ["AMT_CREDIT"],
                  "Description": ["Credit amount (from file)"], "Special": [""]}).to_csv(
        tmp_path / "HomeCredit_columns_description.csv", index=False, encoding="latin1")
    descriptions = load_descriptions(tmp_path)
    assert descriptions["AMT_CREDIT"] == "Credit amount (from file)"
    assert "EXT_SOURCE_2" in load_descriptions(tmp_path / "missing")
