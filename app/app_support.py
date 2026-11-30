"""Shared paths, cached artifact loading and styling for the RiskAegis UI.

Every loader returns None (never placeholder data) when its artifact is absent,
so pages can state clearly what is unavailable.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.local_explain import build_tree_explainer, load_descriptions  # noqa: E402  (path set above)
from src.predict import (  # noqa: E402
    ArtifactError,
    RiskPredictor,
    model_display_name,
)

PROCESSED_DIR = Path(os.environ.get("RISKAEGIS_PROCESSED_DIR", PROJECT_ROOT / "data" / "processed"))
MODELS_DIR = Path(os.environ.get("RISKAEGIS_MODELS_DIR", PROJECT_ROOT / "models"))
# Committed metadata always comes from the repository, even if artifacts live elsewhere.
METADATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ANALYSIS_DIR = REPORTS_DIR / "analysis"
EVALUATION_DIR = REPORTS_DIR / "evaluation"

PALETTE = {
    "navy": "#0f2747",
    "blue": "#2563eb",
    "teal": "#0d9488",
    "amber": "#d97706",
    "red": "#b91c1c",
    "muted": "#64748b",
}
VARIANT_COLORS = {"Baseline": PALETTE["blue"], "PCA-50": PALETTE["amber"]}


# Shows a path relative to the project folder, e.g. 'reports/analysis/x.png'.
# Falls back to the full path if the file is outside the project.
def relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------- loaders

# Creates the RiskPredictor once and keeps it in Streamlit's cache across page reloads.
# Failures are not cached, so fixing a missing artifact works without restarting the app.
@st.cache_resource(show_spinner="Loading preprocessing pipeline…")
def _cached_predictor() -> RiskPredictor:
    # Exceptions are not cached by Streamlit, so a fixed artifact is picked up on rerun.
    return RiskPredictor(PROCESSED_DIR, MODELS_DIR)


# Returns the cached predictor, or None plus the error message if artifacts cannot be loaded.
# Lets pages show a clear 'prediction unavailable' message instead of crashing.
def get_predictor() -> tuple[RiskPredictor | None, str | None]:
    """The cached predictor (models load lazily, once each), or (None, reason).

    Never trains anything.
    """
    try:
        return _cached_predictor(), None
    except ArtifactError as exc:
        return None, str(exc)
    except Exception as exc:  # e.g. unpickling failure from a library mismatch
        return None, f"{type(exc).__name__}: {exc}"


# Returns the cached test labels and scores of one model on the saved held-out split.
# Caching avoids re-scoring tens of thousands of rows every time a slider moves.
@st.cache_data(show_spinner="Scoring the saved held-out test set…", max_entries=12)
def heldout_scores(model_key: str) -> tuple[np.ndarray, np.ndarray]:
    """(y_test, scores) from a saved model on the saved held-out split. Raises if unavailable."""
    return _cached_predictor().heldout_scores(model_key)


# Builds and caches the SHAP TreeExplainer for one model.
# Reused for every applicant explanation, so it is created only once per model.
@st.cache_resource(show_spinner="Preparing the Tree SHAP explainer…")
def tree_explainer(model_key: str) -> Any:
    return build_tree_explainer(_cached_predictor(), model_key)


# Loads and caches the plain-English meanings of the application columns.
# Used in the 'Meaning' column of the applicant explanation table.
@st.cache_data(show_spinner=False)
def feature_descriptions() -> dict[str, str]:
    return load_descriptions(PROJECT_ROOT / "data" / "raw")


# Reads a JSON file and caches it; returns None if the file does not exist.
# Missing files are reported by the pages, never replaced with made-up data.
@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# Reads a CSV report and caches it; returns None if the file does not exist.
# All report tables in the UI are loaded through this function.
@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


# Loads reports/model_comparison.csv and adds display columns (Model, Algorithm, Variant).
# Also maps the selected-threshold metric columns (falling back to default 0.5) to the simple names the pages expect.
def model_comparison() -> pd.DataFrame | None:
    """Load comparison metrics with stable UI columns across evaluation schemas."""
    data = load_csv(str(REPORTS_DIR / "model_comparison.csv"))
    if data is None or "model" not in data:
        return None
    data = data.copy()
    model_keys: list[str] = []
    for model_key in data["model"].tolist():
        if not isinstance(model_key, str):
            raise ValueError("Model comparison report contains a missing or non-text model key")
        model_keys.append(model_key)
    for metric in ("accuracy", "precision", "recall", "f1"):
        if metric not in data:
            for source in (f"selected_{metric}", f"default_{metric}"):
                if source in data:
                    data[metric] = data[source]
                    break
    data["Model"] = [model_display_name(key) for key in model_keys]
    data["Algorithm"] = [
        model_display_name(key.removesuffix("_pca")) for key in model_keys
    ]
    data["Variant"] = [
        "PCA-50" if key.endswith("_pca") else "Baseline" for key in model_keys
    ]
    return data


# Returns the committed preprocessing metadata (split sizes, features, run ID).
# Used by the Dashboard overview and the Data & EDA tab.
def preprocessing_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_PROCESSED_DIR / "preprocessing_metadata.json"))


# Returns the committed baseline training metadata (class counts, settings, run ID).
# Used for the 'Models trained' count and the default rate on the Dashboard.
def training_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_MODELS_DIR / "training_metadata.json"))


# Returns the committed PCA training metadata (components, variance kept, models).
# Used for the PCA summary line on the Dashboard.
def pca_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_MODELS_DIR / "pca_training_metadata.json"))


# Returns reports/model_comparison.json with full per-model metrics and confusion matrices.
# Used for the high/low-risk shares chart and the majority-class accuracy.
def evaluation_json() -> dict[str, Any] | None:
    return load_json(str(REPORTS_DIR / "model_comparison.json"))


# Returns the saved SHAP and native feature-importance table.
# Used by the charts and tables on the Explainability page.
def feature_explanations() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "feature_explanations.csv"))


# Returns the saved feature/PCA ablation results table.
# Used by the ablation section of the Model Comparison page.
def feature_ablation() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "feature_ablation.csv"))


# Returns the saved per-model error counts (defaults caught, missed, false alarms).
# Used by the 'Errors on the test set' table.
def error_summary() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "error_summary.csv"))


# Returns the saved error rates per applicant segment (e.g. by gender or income quartile).
# Used by the error-analysis chart on the Model Comparison page.
def error_segments() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "error_rates_by_segment.csv"))


# Returns the saved table of missed defaults shared between pairs of models.
# Used by the cross-model overlap section of the Model Comparison page.
def false_negative_overlap() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "false_negative_overlap.csv"))


SAVED_MODEL_FILES = tuple(
    f"{name}{suffix}.joblib"
    for suffix in ("", "_pca")
    for name in ("decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost")
)


# Checks whether the saved reports match this machine's model files and preprocessing run.
# Returns 'verified', 'models_missing' or 'different_run' plus a message for the pages to show.
def saved_results_status() -> dict[str, Any]:
    """Say whether the saved evaluation reports are backed by the models and data on this machine.

    reports/ is committed to git, but models/*.joblib and the processed matrices
    are not, so a fresh copy of the project can show results whose models are
    absent. Returns {"state": "verified" | "models_missing" | "different_run",
    "message": str}; nothing here changes or hides the saved results.
    """
    evaluation = load_json(str(REPORTS_DIR / "evaluation_metadata.json")) or {}
    report_run = evaluation.get("pipeline_run_id")
    generated = str(evaluation.get("generated_at_utc", "unknown time"))[:16].replace("T", " ")
    local_run = (load_json(str(PROCESSED_DIR / "preprocessing_metadata.json")) or {}).get("generated_at_utc")
    trained_run = (load_json(str(MODELS_DIR / "training_metadata.json")) or {}).get("pipeline_run_id")
    missing = [name for name in SAVED_MODEL_FILES if not (MODELS_DIR / name).exists()]

    if missing:
        example = "models/xgboost.joblib" if "xgboost.joblib" in missing else f"models/{missing[0]}"
        return {
            "state": "models_missing",
            "message": (
                f"**Saved results only.** The metrics on this page are read from the report files in "
                f"`reports/` (generated {generated} UTC from preprocessing run `{report_run}`). "
                f"{len(missing)} of {len(SAVED_MODEL_FILES)} model files they describe — e.g. `{example}` — "
                "are not present in this environment (model binaries are not stored in git), so these "
                "results cannot be re-checked or used for predictions here."
            ),
        }
    if not report_run or report_run != local_run or trained_run != local_run:
        return {
            "state": "different_run",
            "message": (
                f"**Saved results may be out of date.** The reports come from preprocessing run "
                f"`{report_run}`, the processed data here is from run `{local_run}` and the models were "
                f"trained on run `{trained_run}`. Re-run `python src/train_models.py`, "
                "`python src/evaluate.py` and the analysis scripts so all results come from one run."
            ),
        }
    return {"state": "verified", "message": ""}


# Makes encoded feature names readable, e.g. removes 'numerical__' and marks missing flags.
# Used to label features in the explainability charts.
def clean_feature_name(name: str) -> str:
    """'numerical__missingindicator_X' -> 'X (missing flag)'; strip transformer prefixes."""
    name = name.split("__", 1)[-1]
    if name.startswith("missingindicator_"):
        return f"{name.removeprefix('missingindicator_')} (missing flag)"
    return name


# --------------------------------------------------------------------- styling
CSS = f"""
<style>
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }}
h1, h2, h3 {{ color: {PALETTE['navy']}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: #0f2747; }}
[data-testid="stSidebar"] * {{ color: #e2e8f0 !important; }}
[data-testid="stSidebar"] hr {{ border-color: #334155; }}
[data-testid="stMetric"] {{
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 0.9rem 1rem; box-shadow: 0 1px 2px rgba(15, 39, 71, 0.06);
}}
[data-testid="stMetricLabel"] p {{ color: {PALETTE['muted']}; font-size: 0.82rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.04em; }}
[data-testid="stMetricValue"] {{ color: {PALETTE['navy']}; font-weight: 700; }}
.ra-hero {{ background: linear-gradient(120deg, #0f2747 0%, #1e40af 100%); color: #fff;
    border-radius: 14px; padding: 1.6rem 1.8rem; margin-bottom: 1.4rem; }}
.ra-hero h1 {{ color: #fff; margin: 0 0 0.3rem 0; font-size: 1.9rem; }}
.ra-hero p {{ color: #dbeafe; margin: 0; font-size: 1rem; }}
.ra-badge {{ display: inline-block; padding: 0.45rem 0.9rem; border-radius: 999px;
    font-weight: 700; font-size: 1rem; }}
.ra-badge.high {{ background: #fee2e2; color: {PALETTE['red']}; border: 1px solid #fecaca; }}
.ra-badge.low {{ background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }}
.ra-note {{ color: {PALETTE['muted']}; font-size: 0.88rem; }}
/* Loan annuity field (key "sp_annuity"): inside a form Streamlit draws "Press Enter to submit form"
   inside the box on focus, over the "Not provided" placeholder. Hide that hint; Enter still submits. */
.st-key-sp_annuity [data-testid="InputInstructions"] {{ display: none; }}
</style>
"""


# Adds the app's custom CSS (colours, metric cards, title banner) to the page.
# Called once at start-up so every page has the same look.
def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# Draws the blue title banner with the page name and a short description.
# Used at the top of every page so titles look consistent.
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ra-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# Shows warnings collected while loading artifacts, e.g. a scikit-learn version mismatch.
# Displayed in a collapsible box so users know the results may be affected.
def show_load_warnings(predictor: RiskPredictor) -> None:
    if predictor.load_warnings:
        with st.expander(f"⚠️ {len(predictor.load_warnings)} artifact loading warning(s)"):
            st.caption(
                "Usually a library-version mismatch between the environment that saved the "
                "artifacts and this one. Align versions (see README) before relying on results."
            )
            for message in predictor.load_warnings:
                st.code(message, language=None)
