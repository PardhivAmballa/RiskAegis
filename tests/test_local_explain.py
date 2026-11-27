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


@pytest.fixture(scope="module")
def predictor(synthetic_artifacts):
    return RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models)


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


@pytest.mark.parametrize("model_key, text", [("adaboost", "Kernel SHAP"), ("xgboost_pca", "principal components")])
def test_unsupported_models_explain_why(predictor, model_key, text):
    assert text in unavailable_reason(model_key)
    with pytest.raises(ExplanationUnavailable, match=text):
        explain_applicant(predictor, model_key, APPLICANT)


def test_invalid_applicant_not_explained(predictor):
    with pytest.raises(ExplanationUnavailable, match="invalid numeric"):
        explain_applicant(predictor, "xgboost", pd.DataFrame([{"AMT_CREDIT": "abc", "EXT_SOURCE_2": 0.5}]))


def test_raw_feature_mapping():
    categorical = ["NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "CODE_GENDER"]
    assert raw_feature_of("numerical__AMT_CREDIT", categorical) == "AMT_CREDIT"
    assert raw_feature_of("numerical__missingindicator_EXT_SOURCE_1", categorical) == "EXT_SOURCE_1"
    assert raw_feature_of("numerical__DAYS_EMPLOYED_IS_PLACEHOLDER", categorical) == "DAYS_EMPLOYED"
    assert raw_feature_of("categorical__NAME_INCOME_TYPE_Commercial associate", categorical) == "NAME_INCOME_TYPE"
    assert raw_feature_of("categorical__CODE_GENDER___MISSING__", categorical) == "CODE_GENDER"


def test_descriptions_file_overrides_builtin(tmp_path):
    pd.DataFrame({"Table": ["application_{train|test}.csv"], "Row": ["AMT_CREDIT"],
                  "Description": ["Credit amount (from file)"], "Special": [""]}).to_csv(
        tmp_path / "HomeCredit_columns_description.csv", index=False, encoding="latin1")
    descriptions = load_descriptions(tmp_path)
    assert descriptions["AMT_CREDIT"] == "Credit amount (from file)"
    assert "EXT_SOURCE_2" in load_descriptions(tmp_path / "missing")
