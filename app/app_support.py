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


def relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading preprocessing pipeline…")
def _cached_predictor() -> RiskPredictor:
    # Exceptions are not cached by Streamlit, so a fixed artifact is picked up on rerun.
    return RiskPredictor(PROCESSED_DIR, MODELS_DIR)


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


@st.cache_data(show_spinner="Scoring the saved held-out test set…", max_entries=12)
def heldout_scores(model_key: str) -> tuple[np.ndarray, np.ndarray]:
    """(y_test, scores) from a saved model on the saved held-out split. Raises if unavailable."""
    return _cached_predictor().heldout_scores(model_key)


@st.cache_resource(show_spinner="Preparing the Tree SHAP explainer…")
def tree_explainer(model_key: str) -> Any:
    return build_tree_explainer(_cached_predictor(), model_key)


@st.cache_data(show_spinner=False)
def feature_descriptions() -> dict[str, str]:
    return load_descriptions(PROJECT_ROOT / "data" / "raw")


@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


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
            for source in (f"default_{metric}", f"selected_{metric}"):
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


def preprocessing_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_PROCESSED_DIR / "preprocessing_metadata.json"))


def training_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_MODELS_DIR / "training_metadata.json"))


def pca_metadata() -> dict[str, Any] | None:
    return load_json(str(METADATA_MODELS_DIR / "pca_training_metadata.json"))


def evaluation_json() -> dict[str, Any] | None:
    return load_json(str(REPORTS_DIR / "model_comparison.json"))


def feature_explanations() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "feature_explanations.csv"))


def feature_ablation() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "feature_ablation.csv"))


def error_summary() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "error_summary.csv"))


def error_segments() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "error_rates_by_segment.csv"))


def false_negative_overlap() -> pd.DataFrame | None:
    return load_csv(str(ANALYSIS_DIR / "false_negative_overlap.csv"))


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
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ra-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def show_load_warnings(predictor: RiskPredictor) -> None:
    if predictor.load_warnings:
        with st.expander(f"⚠️ {len(predictor.load_warnings)} artifact loading warning(s)"):
            st.caption(
                "Usually a library-version mismatch between the environment that saved the "
                "artifacts and this one. Align versions (see README) before relying on results."
            )
            for message in predictor.load_warnings:
                st.code(message, language=None)
