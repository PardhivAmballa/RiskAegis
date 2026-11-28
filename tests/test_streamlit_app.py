"""Headless Streamlit UI tests (streamlit.testing.v1.AppTest).

- Report pages are checked against the committed reports/ and metadata files.
- Prediction pages are checked (a) with no model artifacts -> explicit error, and
  (b) with the synthetic TEST-ONLY artifacts from conftest.py, via the
  RISKAEGIS_PROCESSED_DIR / RISKAEGIS_MODELS_DIR overrides read by app/app_support.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.predict import RiskPredictor

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app" / "streamlit_app.py"
DASHBOARD, SINGLE, BATCH, COMPARISON, EXPLAIN = (
    "📊  Dashboard", "👤  Single Applicant", "📁  Batch Prediction", "⚖️  Model Comparison", "🔍  Explainability",
)
TIMEOUT = 180


# Test fixture that points the app at chosen artifact folders for each test.
# Also clears Streamlit caches so one test cannot reuse another test's data.
@pytest.fixture
def app_env(monkeypatch):
    """Point the app at artifact dirs and reset module/cache state between runs."""

    # Sets the artifact folders, starts in the project folder and forces a fresh app_support import.
    # Called by each test with the folders that test needs.
    def configure(processed: Path, models: Path) -> None:
        monkeypatch.chdir(REPO)  # the app is launched from the repository root
        monkeypatch.setenv("RISKAEGIS_PROCESSED_DIR", str(processed))
        monkeypatch.setenv("RISKAEGIS_MODELS_DIR", str(models))
        sys.modules.pop("app_support", None)  # re-read the env overrides
        st.cache_data.clear()
        st.cache_resource.clear()

    yield configure
    sys.modules.pop("app_support", None)
    st.cache_data.clear()
    st.cache_resource.clear()


# Starts the app headlessly and switches to the given page in the sidebar.
# Fails the test straight away if the page raises an exception.
def open_page(page: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# Collects all metric cards on the current page as {label: value}.
# Makes it easy to compare displayed numbers with the expected values.
def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


# --------------------------------------------------------- without artifacts

# Checks the Dashboard, Comparison and Explainability pages open without errors.
# Uses empty artifact folders, so only the committed reports are available.
@pytest.mark.parametrize("page", [DASHBOARD, COMPARISON, EXPLAIN])
def test_report_pages_render(app_env, tmp_path, page):
    app_env(tmp_path, tmp_path)
    at = open_page(page)
    assert not at.error


# Checks prediction pages show 'Prediction is unavailable' when artifacts are missing.
# Also checks that no score of any kind is displayed.
@pytest.mark.parametrize("page", [SINGLE, BATCH])
def test_prediction_pages_explain_missing_artifacts(app_env, tmp_path, page):
    app_env(tmp_path, tmp_path)
    at = open_page(page)
    assert any("Prediction is unavailable" in e.value for e in at.error)
    assert not at.metric  # no score of any kind is shown


# Checks every Dashboard metric card equals the value in the committed metadata and reports.
# Proves the dashboard shows real saved numbers, not made-up ones.
def test_dashboard_matches_committed_files(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    dashboard = open_page(DASHBOARD)
    shown = metrics(dashboard)

    prep = json.loads((REPO / "data/processed/preprocessing_metadata.json").read_text(encoding="utf-8"))
    training = json.loads((REPO / "models/training_metadata.json").read_text(encoding="utf-8"))
    pca = json.loads((REPO / "models/pca_training_metadata.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(REPO / "reports/model_comparison.csv")
    numerical = prep["numerical_features"]
    raw_features = len(numerical) - ("DAYS_EMPLOYED_IS_PLACEHOLDER" in numerical) + len(prep["categorical_features"])

    val_rows = prep.get("val_rows", 0)
    assert shown["Applicants"] == f"{prep['train_rows'] + val_rows + prep['test_rows']:,}"
    assert shown["Training applicants"] == f"{prep['train_rows']:,}"
    held_out = next(m for m in open_page(DASHBOARD).metric if m.label == "Training applicants")
    expected_split_note = (
        f"{val_rows:,} validation; {prep['test_rows']:,} held out for testing"
        if val_rows
        else f"{prep['test_rows']:,} held out for testing"
    )
    assert held_out.delta == expected_split_note
    expected_split = "stratified 70/10/20" if val_rows else "stratified 80/20"
    assert any(expected_split in str(caption.value) for caption in dashboard.caption)
    assert shown["Raw input features"] == str(raw_features)
    assert shown["Model features (encoded)"] == str(prep["transformed_columns"])
    assert shown["Models trained"] == str(len(training["models"]) + len(pca["models"]))
    assert shown["Model files available here"] == "0"
    assert shown["Best ROC-AUC"] == f"{comparison['roc_auc'].max():.4f}"
    assert shown["Best PR-AUC"] == f"{comparison['pr_auc'].max():.4f}"


# Checks switching models on the Comparison and Explainability pages causes no errors.
# Also checks no SHAP reliability warning appears for these models.
def test_comparison_and_explainability_interactions(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    at = open_page(COMPARISON)
    at.selectbox(key="cm_model").set_value("xgboost_pca").run()
    assert not at.exception
    if (REPO / "reports/analysis/feature_ablation.csv").exists():
        at.selectbox(key="ablation_model").set_value("xgboost").run()
        assert not at.exception
        assert any("Feature and PCA ablation" in str(item.value) for item in at.subheader)

    at = open_page(EXPLAIN)
    at.selectbox(key="xai_model").set_value("adaboost").run()
    # Only the saved-results notice may warn here (no model files in tmp_path); no SHAP warning.
    assert not at.exception and not any("numerically implausible" in w.value for w in at.warning)
    assert any("SHAP values were computed" in item.value for item in at.info)
    at.selectbox(key="xai_model").set_value("xgboost_pca").run()
    assert not at.exception and not any("numerically implausible" in w.value for w in at.warning)


# ------------------------------------------------------ synthetic artifacts

# Checks the score shown on the Single Applicant page equals the predictor's own score.
# Runs for XGBoost, its PCA version and AdaBoost.
@pytest.mark.parametrize("model_key", ["xgboost", "xgboost_pca", "adaboost"])
def test_single_prediction_matches_predictor(app_env, synthetic_artifacts, model_key):
    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = open_page(SINGLE)
    at.selectbox(key="single_model").set_value(model_key)
    at.number_input(key="sp_income").set_value(180000.0)
    at.number_input(key="sp_credit").set_value(600000.0)
    at.number_input(key="sp_age").set_value(41.0)
    at.number_input(key="sp_ext2").set_value(0.55)
    at.selectbox(key="sp_CODE_GENDER").set_value("F")
    at.radio(key="sp_emp_status").set_value("Employed — enter duration")
    at.number_input(key="sp_years_emp").set_value(6.0)
    at.button[0].click().run()
    assert not at.exception and not at.error

    expected = RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models).predict_one(
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 600000.0, "DAYS_BIRTH": -round(41 * 365.25),
         "EXT_SOURCE_2": 0.55, "CODE_GENDER": "F", "DAYS_EMPLOYED": -round(6 * 365.25)},
        model_key,
    ).table.iloc[0]
    assert metrics(at)["Default Risk Score"] == f"{expected['default_risk_score']:.3f}"
    assert any(expected["risk_classification"] in m.value for m in at.markdown)


# Checks the form shows friendly errors for missing years employed or an empty form.
# No score may be shown in either case.
@pytest.mark.parametrize(
    "employment, expected_error",
    [("Employed — enter duration", "Enter the years employed"),
     ("Not provided", "Enter at least one applicant field")],
)
def test_single_prediction_form_errors(app_env, synthetic_artifacts, employment, expected_error):
    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = open_page(SINGLE)
    at.radio(key="sp_emp_status").set_value(employment)
    at.button[0].click().run()
    assert not at.exception
    assert any(expected_error in e.value for e in at.error)
    assert "Default Risk Score" not in metrics(at)


# Runs the real app with the file uploader replaced by a fixed CSV file.
# Needed because Streamlit's test tool cannot upload files by itself.
def _batch_app_script():
    """Runs the real app with st.file_uploader returning the file named in RA_UPLOAD.

    AppTest cannot drive a file upload; everything else is the unmodified app.
    """
    import io
    import os
    import runpy
    import sys

    import streamlit as st

    class Upload(io.BytesIO):
        name = "applicants.csv"

    payload = open(os.environ["RA_UPLOAD"], "rb").read()
    upload = Upload(payload)
    upload.size = len(payload)
    st.file_uploader = lambda *args, **kwargs: upload
    sys.path.insert(0, os.environ["RA_APP_DIR"])
    runpy.run_path(os.environ["RA_APP"], run_name="__main__")


# Checks the whole batch flow: validation counts, scoring, results table and downloads.
# Also checks that a different uploaded file never shows the previous file's results.
def test_batch_prediction_flow(app_env, synthetic_artifacts, tmp_path, monkeypatch):
    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    frame = pd.read_csv(synthetic_artifacts.applicants_csv).astype({"AMT_CREDIT": object})
    frame.loc[3, "AMT_CREDIT"] = "not-a-number"
    frame = frame.assign(UNRELATED="x", TARGET=0).drop(columns=["EXT_SOURCE_1", "OWN_CAR_AGE"])
    upload = tmp_path / "upload.csv"
    frame.to_csv(upload, index=False)
    monkeypatch.setenv("RA_UPLOAD", str(upload))
    monkeypatch.setenv("RA_APP", str(APP))
    monkeypatch.setenv("RA_APP_DIR", str(APP.parent))

    original_uploader = st.file_uploader
    try:
        at = AppTest.from_function(_batch_app_script, default_timeout=TIMEOUT).run()
        at.sidebar.radio[0].set_value(BATCH).run()
        assert not at.exception, [e.value for e in at.exception]
        shown = metrics(at)
        assert shown["Rows"] == "200" and shown["Valid rows"] == "199"
        assert shown["Recognised features"] == "118 / 120"
        assert any("1 row(s) are invalid" in w.value for w in at.warning)

        at.selectbox(key="batch_model").set_value("xgboost_pca").run()
        next(b for b in at.button if b.label == "Score applicants").click().run()
        assert not at.exception and not at.error
        shown = metrics(at)
        assert shown["Scored applicants"] == "199" and shown["Invalid rows"] == "1"

        table = at.dataframe[-1].value
        expected = RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models).predict(
            pd.read_csv(upload, low_memory=False), "xgboost_pca").table
        np.testing.assert_allclose(table["default_risk_score"].astype(float), expected["default_risk_score"])
        assert table.loc[3, "status"] == "invalid" and "AMT_CREDIT" in table.loc[3, "issues"]
        downloads = [e for e in at.get("download_button")]
        assert len(downloads) == 2  # template + predictions

        # Re-uploading a different file must not show the previous file's results.
        frame.head(50).to_csv(upload, index=False)
        at.run()
        assert not at.exception
        assert "Scored applicants" not in metrics(at)
        assert metrics(at)["Rows"] == "50"
    finally:
        st.file_uploader = original_uploader


# ============================================================ optional features
POLICY = "🎯  Risk Policy Simulator"


# Returns the labels of all download buttons on the current page.
# Used to check that the report download buttons are present.
def _download_labels(at: AppTest) -> list[str]:
    return [element.proto.label for element in at.get("download_button")]


# Checks the Risk Policy Simulator shows 'Prediction is unavailable' without artifacts.
# No metrics may be shown.
def test_policy_page_without_artifacts(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    at = open_page(POLICY)
    assert any("Prediction is unavailable" in e.value for e in at.error)
    assert not at.metric


# Checks the simulator's counts, metrics and costs match src/policy.py computed directly.
# Also checks the cheapest threshold updates when the cost ratio changes.
def test_policy_heldout_matches_policy_module(app_env, synthetic_artifacts):
    from src import policy

    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = open_page(POLICY)
    at.selectbox(key="policy_model").set_value("xgboost").run()
    at.slider(key="policy_threshold").set_value(0.3).run()
    assert not at.exception and not at.error

    labels, scores = RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models).heldout_scores("xgboost")
    outcome = policy.threshold_outcome(scores, 0.3, labels)
    best = policy.optimal_threshold(policy.threshold_sweep(scores, labels, 10.0, 1.0))
    shown = metrics(at)
    assert shown["High risk — declined"] == f"{outcome.high_risk:,}"
    assert shown["Low risk — approved"] == f"{outcome.low_risk:,}"
    assert shown["Recall (defaults caught)"] == f"{outcome.recall:.1%}"
    assert shown["Precision"] == f"{outcome.precision:.1%}"
    assert shown["F1-score (default class)"] == f"{outcome.f1:.3f}"
    assert shown["Cost at threshold"] == f"{policy.policy_cost(outcome.fn, outcome.fp, 10, 1):,.0f}"
    assert shown["Lowest-cost threshold"] == f"{best['threshold']:.2f}"

    at.number_input(key="policy_cost_fn").set_value(1.0).run()  # 1:1 costs
    best_1_1 = policy.optimal_threshold(policy.threshold_sweep(scores, labels, 1.0, 1.0))
    assert metrics(at)["Lowest-cost threshold"] == f"{best_1_1['threshold']:.2f}"


# Checks the simulator works with an uploaded CSV, both with and without a TARGET column.
# Without TARGET only the counts are shown, plus an explanation.
@pytest.mark.parametrize("labelled", [True, False], ids=["with-TARGET", "without-TARGET"])
def test_policy_upload(app_env, synthetic_artifacts, tmp_path, monkeypatch, labelled):
    from src import policy

    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    frame = synthetic_artifacts.labelled if labelled else synthetic_artifacts.labelled.drop(columns=["TARGET"])
    upload = tmp_path / "policy.csv"
    frame.to_csv(upload, index=False)
    monkeypatch.setenv("RA_UPLOAD", str(upload))
    monkeypatch.setenv("RA_APP", str(APP))
    monkeypatch.setenv("RA_APP_DIR", str(APP.parent))
    original_uploader = st.file_uploader
    try:
        at = AppTest.from_function(_batch_app_script, default_timeout=TIMEOUT).run()
        at.sidebar.radio[0].set_value(POLICY).run()
        at.selectbox(key="policy_model").set_value("random_forest").run()
        at.radio(key="policy_source").set_value("Upload applicant CSV").run()
        assert not at.exception and not at.error

        scores = RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models).predict(
            pd.read_csv(upload), "random_forest").table["default_risk_score"].to_numpy()
        outcome = policy.threshold_outcome(scores, 0.5, frame["TARGET"].to_numpy() if labelled else None)
        shown = metrics(at)
        assert shown["High risk — declined"] == f"{outcome.high_risk:,}"
        if labelled:
            assert shown["Recall (defaults caught)"] == f"{outcome.recall:.1%}"
            assert "Lowest-cost threshold" in shown
        else:
            assert "Recall (defaults caught)" not in shown
            assert any("No usable `TARGET` labels" in i.value for i in at.info)
    finally:
        st.file_uploader = original_uploader


# Fills in credit amount and EXT_SOURCE_2, chooses a model and submits the form.
# Shared by the explanation tests; fails if the page shows an error.
def _predict_single(at: AppTest, model_key: str) -> AppTest:
    at.selectbox(key="single_model").set_value(model_key)
    at.number_input(key="sp_credit").set_value(600000.0)
    at.number_input(key="sp_ext2").set_value(0.55)
    at.button[0].click().run()
    assert not at.exception and not at.error
    return at


# Checks the explanation table matches the explainer and the report buttons appear.
# Also checks that ticking the report option keeps the result on screen.
def test_single_prediction_explanation_and_report(app_env, synthetic_artifacts):
    from src.local_explain import explain_applicant

    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = _predict_single(open_page(SINGLE), "xgboost")
    assert any("Tree SHAP" in m.value for m in at.markdown)
    table = at.dataframe[-1].value
    expected = explain_applicant(RiskPredictor(synthetic_artifacts.processed, synthetic_artifacts.models), "xgboost",
                                 pd.DataFrame([{"AMT_CREDIT": 600000.0, "EXT_SOURCE_2": 0.55}])).contributions.head(10)
    assert table["Feature"].tolist() == expected["feature"].tolist()
    np.testing.assert_allclose(table["Contribution"], expected["contribution"])
    assert _download_labels(at) == ["Download report (HTML)", "Download report (CSV)"]

    # Toggling the report option reruns the script; the last assessment must persist.
    score = metrics(at)["Default Risk Score"]
    at.checkbox(key="report_inputs").check().run()
    assert not at.exception and metrics(at)["Default Risk Score"] == score
    assert "Download report (HTML)" in _download_labels(at)


# Checks AdaBoost and PCA models show a score plus the reason no explanation is given.
# The report download must still be available.
@pytest.mark.parametrize("model_key, text", [("adaboost", "Kernel SHAP"), ("xgboost_pca", "principal components")])
def test_single_prediction_explanation_unavailable(app_env, synthetic_artifacts, model_key, text):
    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = _predict_single(open_page(SINGLE), model_key)
    assert any(text in i.value for i in at.info)
    assert "Default Risk Score" in metrics(at)
    assert "Download report (HTML)" in _download_labels(at)


# Checks the four Dashboard tabs exist and the ranking options work.
# Also checks the score histogram explains that local artifacts are missing.
def test_dashboard_tabs_without_artifacts(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    at = open_page(DASHBOARD)
    assert [t.label for t in at.tabs] == ["Overview", "Data & EDA", "Model rankings", "Risk distribution"]
    for choice in ("PR-AUC", "Average of both ranks"):
        at.radio(key="dash_rank_by").set_value(choice).run()
        assert not at.exception
    ranking = next(d.value for d in at.dataframe if "PR rank" in d.value.columns)
    comparison = pd.read_csv(REPO / "reports/model_comparison.csv")
    assert ranking["PR-AUC"].iloc[0] == pytest.approx(comparison["pr_auc"].max())
    assert any("not available in this environment" in i.value for i in at.info)


# Checks the score distribution appears when held-out data and models are available.
# Uses the synthetic test artifacts.
def test_dashboard_distribution_with_heldout(app_env, synthetic_artifacts):
    app_env(synthetic_artifacts.processed, synthetic_artifacts.models)
    at = open_page(DASHBOARD)
    at.selectbox(key="dash_dist_model").set_value("random_forest").run()
    assert not at.exception and not at.error
    assert not any("not available in this environment" in i.value for i in at.info)


# ================================================= PDF-backed results views

# Checks the Data & EDA tab shows the metadata values and all five figures.
# Also checks '__MISSING__' is shown literally rather than as bold text.
def test_dashboard_eda_tab_uses_committed_files(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    at = open_page(DASHBOARD)
    prep = json.loads((REPO / "data/processed/preprocessing_metadata.json").read_text(encoding="utf-8"))
    text = " ".join(m.value for m in at.markdown)
    for value in (prep["target_definition"], prep["numerical_imputation"], prep["categorical_imputation"],
                  str(prep["employment_placeholder"])):
        # Markdown-escaped so that e.g. "__MISSING__" is shown literally rather than rendered bold.
        assert value.replace("_", "\\_") in text
    assert "\\_\\_MISSING\\_\\_" in text
    assert len(at.get("image")) == 5  # three EDA figures + raw/log pair for one financial feature
    at.selectbox(key="eda_feature").set_value("amt_credit").run()
    assert not at.exception and not at.error


# Checks the gender segment table matches the committed error-analysis CSV.
# Also checks that clearing all models shows a message instead of an empty chart.
def test_error_segments_match_committed_csv(app_env, tmp_path):
    app_env(tmp_path, tmp_path)
    at = open_page(COMPARISON)
    at.selectbox(key="err_segment").set_value("CODE_GENDER").run()
    assert not at.exception and not at.error
    table = next(d.value for d in at.dataframe if "CODE_GENDER" in d.value.columns)
    csv = pd.read_csv(REPO / "reports/analysis/error_rates_by_segment.csv")
    expected = csv[(csv["segment"] == "CODE_GENDER") & ~csv["model"].str.endswith("_pca")]
    assert len(table) == len(expected)
    assert sorted(table["false_negative_rate"].round(10)) == sorted(expected["false_negative_rate"].round(10))
    assert sorted(table["rows"]) == sorted(expected["rows"])

    at.multiselect(key="err_models").set_value([]).run()
    assert any("Select at least one model" in i.value for i in at.info)


# ======================================== saved-results provenance notice

# Writes empty placeholder model files plus metadata saying they were trained on `run_id`.
# The notice only checks that files exist and compares run IDs; it never loads them.
def _placeholder_models(directory: Path, run_id: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "_pca"):
        for name in ("decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost"):
            (directory / f"{name}{suffix}.joblib").write_text("", encoding="utf-8")
    (directory / "training_metadata.json").write_text(json.dumps({"pipeline_run_id": run_id}), encoding="utf-8")
    return directory


# Writes a processed-data folder whose preprocessing metadata names run `run_id`.
# Used to simulate a machine whose local run matches or differs from the reports.
def _processed_run(directory: Path, run_id: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "preprocessing_metadata.json").write_text(
        json.dumps({"generated_at_utc": run_id}), encoding="utf-8")
    return directory


REPORT_RUN = json.loads((REPO / "reports/evaluation_metadata.json").read_text(encoding="utf-8"))["pipeline_run_id"]


# Checks the 'Saved results only' notice appears when the model files are missing.
# The saved results must still be shown, clearly labelled as saved.
@pytest.mark.parametrize("page", [DASHBOARD, COMPARISON, EXPLAIN])
def test_saved_results_flagged_when_model_files_missing(app_env, tmp_path, page):
    app_env(tmp_path, tmp_path)
    at = open_page(page)
    notice = [w.value for w in at.warning if "Saved results only" in w.value]
    assert notice and "models/xgboost.joblib" in notice[0] and "10 of 10" in notice[0]
    # The saved results themselves are still shown, labelled as such.
    if page == DASHBOARD:
        assert "Best ROC-AUC" in metrics(at)


# Checks a notice appears when the reports come from a different preprocessing run.
# The notice must name the run the reports came from.
def test_saved_results_flagged_when_from_a_different_run(app_env, tmp_path):
    app_env(_processed_run(tmp_path / "processed", "2030-01-01T00:00:00+00:00"),
            _placeholder_models(tmp_path / "models", "2030-01-01T00:00:00+00:00"))
    at = open_page(DASHBOARD)
    assert any("may be out of date" in w.value and REPORT_RUN in w.value for w in at.warning)


# Checks no notice appears when reports, models and data all come from the same run.
# Placeholder model files stand in for the real ones.
def test_no_notice_when_reports_match_local_models_and_data(app_env, tmp_path):
    app_env(_processed_run(tmp_path / "processed", REPORT_RUN),
            _placeholder_models(tmp_path / "models", REPORT_RUN))
    at = open_page(DASHBOARD)
    assert not any("Saved results" in w.value for w in at.warning)
