"""RiskAegis — Intelligent Credit Risk Assessment (Streamlit UI).

Launch from the repository root:
    streamlit run app/streamlit_app.py

The UI only loads saved artifacts (preprocessor, models, reports). It never
trains models and never shows results that are not backed by an artifact.
"""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_support as sup
import assessment_report
from assessment_report import AssessmentReport
from src import policy
from src.local_explain import (
    ExplanationUnavailable,
    LocalExplanation,
    explain_applicant,
    unavailable_reason,
)
from src.predict import (
    EMPLOYMENT_PLACEHOLDER,
    ID_COLUMN,
    InputValidationError,
    RiskPredictor,
    ArtifactError,
    model_display_name,
)

st.set_page_config(
    page_title="RiskAegis — Credit Risk Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
sup.apply_style()

APP_TITLE = "RiskAegis — Intelligent Credit Risk Assessment"
NOT_PROVIDED = "— Not provided —"
DAYS_PER_YEAR = 365.25
SCORE_NOTE = (
    "The **Default Risk Score** is the model's class-1 score (`predict_proba`). The models were "
    "trained with class re-weighting to counter the 8% default rate, so scores are shifted upward "
    "and are **not calibrated probabilities** — use them to rank applicants, not as a literal "
    "chance of default. The classification uses the estimator's native `predict()` decision rule "
    "(normally the 0.5 cutoff; exact ties follow the estimator)."
)


# =============================================================== shared helpers
PREDICTION_PAGE_HEADERS = {
    "single": ("Single Applicant Prediction", "Score one applicant with any trained model."),
    "batch": ("Batch Prediction", "Score a CSV of applicants with any trained model."),
    "policy": ("Risk Policy Simulator", "Explore approval thresholds and a cost-sensitive lending trade-off."),
}


# Shows a warning when the displayed results come from saved reports not backed by local models.
# Stops users thinking the saved metrics were produced by model files present on this machine.
def show_saved_results_notice() -> None:
    """Warn when saved report results are not backed by this machine's model files and data."""
    status = sup.saved_results_status()
    if status["state"] != "verified":
        st.warning(status["message"])


# Returns the loaded predictor for a prediction page, or shows why prediction is unavailable.
# Shows the page title and the missing-artifact message instead of a broken page.
def require_predictor(page: str) -> RiskPredictor | None:
    """The loaded predictor, or None after showing the page title and why prediction is unavailable."""
    predictor, error = sup.get_predictor()
    if predictor is None or not predictor.available_models():
        sup.page_header(*PREDICTION_PAGE_HEADERS[page])
    if predictor is None:
        st.error("**Prediction is unavailable** — the saved preprocessing pipeline could not be loaded.")
        st.code(error or "unknown error", language=None, wrap_lines=True)
        st.info(
            "Generate the artifacts with the documented pipeline (README → *Reproduce the "
            "non-UI pipeline*): `python src/preprocessing.py` then `python src/train_models.py`. "
            "The UI never trains models itself."
        )
        return None
    if not predictor.available_models():
        st.error("No trained model files were found in `models/`.")
        st.caption("Missing: " + ", ".join(predictor.missing_artifacts()))
        return None
    return predictor


# Shows a dropdown of the models that can actually run, defaulting to the best ROC-AUC model.
# Returns the selected model key, e.g. 'xgboost'.
def model_selector(predictor: RiskPredictor, key: str) -> str:
    specs = predictor.available_models()
    comparison = sup.model_comparison()
    default_key = "xgboost" if any(s.key == "xgboost" for s in specs) else specs[0].key
    if comparison is not None:
        ranked = comparison[comparison["model"].isin([s.key for s in specs])]
        if not ranked.empty:
            default_key = ranked.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    keys = [s.key for s in specs]

    # Formats one dropdown option as the model name plus its saved ROC-AUC.
    # Helps users choose a model knowing how well it did on the test set.
    def fmt(k: str) -> str:
        label = model_display_name(k)
        if comparison is not None and k in set(comparison["model"]):
            row = comparison.set_index("model").loc[k]
            label += f"  ·  ROC-AUC {row['roc_auc']:.3f}"
        return label

    return st.selectbox("Model", keys, index=keys.index(default_key), format_func=fmt, key=key)


# Returns one model's saved evaluation metrics from model_comparison.csv.
# Returns None if the model is not in the report, and raises an error if it appears twice.
def model_metrics_row(model_key: str) -> pd.Series | None:
    comparison = sup.model_comparison()
    if comparison is None or model_key not in set(comparison["model"]):
        return None
    row = comparison.set_index("model").loc[model_key]
    if not isinstance(row, pd.Series):
        raise ValueError(f"Model comparison report contains duplicate rows for {model_key}")
    return row


# Calculates the accuracy of always predicting 'no default', from the saved test class counts.
# Shown as a baseline so readers understand why accuracy is not the main metric.
def majority_class_accuracy() -> float | None:
    """Test-set share of TARGET=0, from the class supports in reports/model_comparison.json."""
    evaluation = sup.evaluation_json()
    if not evaluation:
        return None
    report = next(iter(evaluation.values())).get("classification_report", {})
    # Class labels as written by src/evaluate.py (target_names).
    negative = report.get("0 - no difficulty", {}).get("support")
    positive = report.get("1 - payment difficulty", {}).get("support")
    if not negative or not positive:
        return None
    return float(negative) / float(negative + positive)


# Creates a chart axis that shows every category label in full.
# Without it, charts hide every other model or feature name when labels are long.
def category_axis(**kwargs: Any) -> alt.Axis:
    """Axis that shows every category label in full (Vega hides overlapping labels by default)."""
    return alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12, **kwargs)


# Draws a horizontal bar chart of one metric for all models, coloured Baseline vs PCA.
# Used for the ROC-AUC and PR-AUC comparison charts.
def bar_chart(data: pd.DataFrame, metric: str, title: str, fmt: str = ".3f") -> alt.Chart:
    order = data.sort_values(metric, ascending=False)["Model"].tolist()
    return (
        alt.Chart(data, title=title)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("Model:N", sort=order, title=None, axis=category_axis()),
            x=alt.X(f"{metric}:Q", title=title, axis=alt.Axis(format=fmt)),
            color=alt.Color(
                "Variant:N",
                scale=alt.Scale(domain=list(sup.VARIANT_COLORS), range=list(sup.VARIANT_COLORS.values())),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Model", "Variant", alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        .properties(height=40 * len(data) + 40)
    )


# ===================================================================== pages

# Builds the Dashboard page with four tabs: Overview, Data & EDA, rankings and risk distribution.
# Shows the saved-results notice first if the reports are not backed by local models.
def page_dashboard() -> None:
    sup.page_header(
        APP_TITLE,
        "Loan default risk scoring on the Home Credit Default Risk application data, "
        "with benchmarked tree and boosting models, PCA variants and explainability.",
    )
    show_saved_results_notice()
    overview, eda, rankings, distribution = st.tabs(["Overview", "Data & EDA", "Model rankings", "Risk distribution"])
    with overview:
        _dashboard_overview()
    with eda:
        _dashboard_eda()
    with rankings:
        _dashboard_rankings()
    with distribution:
        _dashboard_distribution()


EDA_FIGURES = {
    "Target distribution": ("target_distribution.png",
                            "Class balance of TARGET; the minority class motivates class weighting and PR-AUC."),
    "Missing values": ("missing_values.png",
                       "Features with the most missing values. None are dropped: numbers get training medians plus "
                       "missing indicators, categories an explicit missing level."),
    "Employment placeholder": ("employment_distribution.png",
                               "DAYS_EMPLOYED = 365243 is a placeholder, not a duration. It is converted to missing "
                               "plus a DAYS_EMPLOYED_IS_PLACEHOLDER flag."),
}
FINANCIAL_FEATURES = ("amt_income_total", "amt_credit", "amt_annuity", "amt_goods_price")


# Shows the data preparation choices and the EDA figures saved by the notebook.
# Reads values from preprocessing_metadata.json and images from reports/figures/.
def _dashboard_eda() -> None:
    """Committed EDA figures (notebooks/01_eda_exploration.ipynb) and recorded preprocessing choices."""
    prep = sup.preprocessing_metadata()
    st.markdown("##### Data preparation (from data/processed/preprocessing_metadata.json)")
    if prep is None:
        st.warning("`data/processed/preprocessing_metadata.json` not found.")
    else:
        # Reads one metadata value and escapes the Markdown symbols in it.
        # Keeps names like '__MISSING__' visible instead of them being turned into bold text.
        def text(key: str) -> str:
            # Metadata strings contain e.g. "__MISSING__", which Markdown would render as bold.
            return str(prep.get(key, "")).replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")

        st.markdown(
            f"- **Target:** `{prep.get('target')}`: {text('target_definition')}.\n"
            f"- **Applicant ID:** `{prep.get('applicant_id')}` is kept for traceability only and never used as "
            "a model input.\n"
            "- **Leakage control:** only the application table is used, which is information available at "
            "application time. No post-approval repayment, recovery or collection data is joined.\n"
            f"- **Numerical missing values:** {text('numerical_imputation')}.\n"
            f"- **Categorical missing values:** {text('categorical_imputation')}.\n"
            f"- **Employment placeholder:** `DAYS_EMPLOYED = {prep.get('employment_placeholder')}` → missing plus "
            f"`{prep.get('employment_placeholder_indicator')}`.\n"
            f"- **Split:** stratified, test size {prep.get('test_size')}, seed {prep.get('random_state')}. "
            "All transforms are fitted on the training split only."
        )

    figures_dir = sup.REPORTS_DIR / "figures"
    st.markdown("##### Exploratory figures (reports/figures)")
    available = {name: spec for name, spec in EDA_FIGURES.items() if (figures_dir / spec[0]).exists()}
    if not available:
        st.info("No EDA figures found in `reports/figures/`. Run notebooks/01_eda_exploration.ipynb.")
        return
    columns = st.columns(len(available))
    for column, (name, (filename, caption)) in zip(columns, available.items()):
        with column:
            st.markdown(f"**{name}**")
            st.image(str(figures_dir / filename), width="stretch")
            st.caption(caption)

    choices = [f for f in FINANCIAL_FEATURES if (figures_dir / f"{f}_distribution.png").exists()]
    if choices:
        st.markdown("**Financial feature distributions**")
        feature = st.selectbox("Feature", choices, format_func=str.upper, key="eda_feature")
        c1, c2 = st.columns(2)
        c1.image(str(figures_dir / f"{feature}_distribution.png"), caption="Raw scale", width="stretch")
        log_path = figures_dir / f"{feature}_log_distribution.png"
        if log_path.exists():
            c2.image(str(log_path), caption="log(1 + x) scale, for visualisation only", width="stretch")
        st.caption("Extreme values are kept: the tree-based models are insensitive to monotonic scale, and the "
                   "log scale is used for visualisation only.")


# Shows models ranked by ROC-AUC, PR-AUC or both, with a scatter and a baseline-vs-PCA chart.
# All numbers come from the saved model_comparison.csv.
def _dashboard_rankings() -> None:
    data = sup.model_comparison()
    if data is None:
        st.warning("`reports/model_comparison.csv` not found — run `python src/evaluate.py`.")
        return
    ranked = data.assign(
        roc_rank=data["roc_auc"].rank(ascending=False, method="min").astype(int),
        pr_rank=data["pr_auc"].rank(ascending=False, method="min").astype(int),
    )
    ranked["mean_rank"] = (ranked["roc_rank"] + ranked["pr_rank"]) / 2
    rank_by = st.radio("Rank by", ["ROC-AUC", "PR-AUC", "Average of both ranks"], horizontal=True,
                       key="dash_rank_by")
    sort_col = {"ROC-AUC": "roc_rank", "PR-AUC": "pr_rank", "Average of both ranks": "mean_rank"}[rank_by]
    ranked = ranked.sort_values([sort_col, "roc_auc"], ascending=[True, False])

    c1, c2 = st.columns([1.45, 1])
    with c1:
        st.dataframe(
            ranked[["Model", "Variant", "roc_auc", "roc_rank", "pr_auc", "pr_rank", "mean_rank"]].rename(columns={
                "roc_auc": "ROC-AUC", "roc_rank": "ROC rank", "pr_auc": "PR-AUC", "pr_rank": "PR rank",
                "mean_rank": "Avg rank"}),
            hide_index=True, width="stretch",
            column_config={"ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                           "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                           "Avg rank": st.column_config.NumberColumn(format="%.1f")},
        )
    with c2:
        legend_pick = alt.selection_point(fields=["Variant"], bind="legend")
        scatter = (
            alt.Chart(data, title="ROC-AUC vs PR-AUC (click legend to filter)")
            .mark_circle(size=140)
            .encode(
                x=alt.X("roc_auc:Q", title="ROC-AUC", scale=alt.Scale(zero=False)),
                y=alt.Y("pr_auc:Q", title="PR-AUC", scale=alt.Scale(zero=False)),
                color=alt.Color("Variant:N", scale=alt.Scale(domain=list(sup.VARIANT_COLORS),
                                                             range=list(sup.VARIANT_COLORS.values())),
                                legend=alt.Legend(orient="bottom", title=None)),
                opacity=alt.condition(legend_pick, alt.value(0.95), alt.value(0.15)),
                tooltip=["Model", alt.Tooltip("roc_auc:Q", format=".4f"), alt.Tooltip("pr_auc:Q", format=".4f")],
            )
            .add_params(legend_pick)
            .properties(height=300)
        )
        st.altair_chart(scatter, width="stretch")

    st.markdown("##### Baseline vs PCA-50 (ROC-AUC)")
    paired = data.pivot_table(index="Algorithm", columns="Variant", values="roc_auc").dropna()
    if paired.empty or not {"Baseline", "PCA-50"}.issubset(paired.columns):
        st.info("Baseline and PCA results are not both available.")
        return
    long = paired.reset_index().melt(id_vars="Algorithm", var_name="Variant", value_name="roc_auc")
    order = paired.sort_values("Baseline", ascending=False).index.tolist()
    line = alt.Chart(long).mark_line(color="#cbd5e1", strokeWidth=3).encode(
        y=alt.Y("Algorithm:N", sort=order, title=None, axis=category_axis()), x=alt.X("roc_auc:Q", title="ROC-AUC", scale=alt.Scale(zero=False)),
        detail="Algorithm:N")
    points = alt.Chart(long).mark_circle(size=150).encode(
        y=alt.Y("Algorithm:N", sort=order), x="roc_auc:Q",
        color=alt.Color("Variant:N", scale=alt.Scale(domain=list(sup.VARIANT_COLORS), range=list(sup.VARIANT_COLORS.values())),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Algorithm", "Variant", alt.Tooltip("roc_auc:Q", format=".4f")])
    st.altair_chart((line + points).properties(height=40 * len(order) + 40), width="stretch")
    st.caption("From reports/model_comparison.csv (held-out test set).")


# Shows high/low-risk shares from saved confusion matrices and the test score distribution.
# The score histogram needs local model files; otherwise an explanation is shown instead.
def _dashboard_distribution() -> None:
    evaluation = sup.evaluation_json()
    if evaluation:
        rows = []
        for key, values in evaluation.items():
            (tn, fp), (fn, tp) = values["confusion_matrix"]
            total = tn + fp + fn + tp
            rows += [{"Model": model_display_name(key), "Class": "High risk (flagged)", "Applicants": fp + tp,
                      "Share": (fp + tp) / total},
                     {"Model": model_display_name(key), "Class": "Lower risk", "Applicants": tn + fn,
                      "Share": (tn + fn) / total}]
        shares = pd.DataFrame(rows)
        order = (shares[shares["Class"] == "High risk (flagged)"].sort_values("Share")["Model"].tolist())
        st.markdown("##### High-risk vs lower-risk classifications on the test set")
        chart = (
            alt.Chart(shares).mark_bar()
            .encode(
                y=alt.Y("Model:N", sort=order, title=None, axis=category_axis()),
                x=alt.X("Share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of test applicants"),
                color=alt.Color("Class:N", scale=alt.Scale(domain=["High risk (flagged)", "Lower risk"],
                                                           range=[sup.PALETTE["red"], "#cbd5e1"]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Model", "Class", alt.Tooltip("Applicants:Q", format=","), alt.Tooltip("Share:Q", format=".1%")],
            )
            .properties(height=36 * shares["Model"].nunique() + 40)
        )
        st.altair_chart(chart, width="stretch")
        st.caption("From the saved confusion matrices in reports/model_comparison.json (decision rule score ≥ 0.5).")
    else:
        st.warning("`reports/model_comparison.json` not found — classification shares unavailable.")

    st.markdown("##### Default Risk Score distribution (held-out test set)")
    predictor, _ = sup.get_predictor()
    if predictor is None or not predictor.available_models():
        st.info("Score distributions need the saved preprocessor, model files and held-out matrices "
                "(`data/processed/X_test.npz`, `y_test.npy`), which are not available in this environment. "
                "Nothing is estimated in their place.")
        return
    model_key = model_selector(predictor, "dash_dist_model")
    ok, reason = predictor.heldout_available(model_key)
    if not ok:
        st.info(reason)
        return
    try:
        labels, scores = sup.heldout_scores(model_key)
    except Exception as exc:
        st.error(f"Could not score the held-out test set ({type(exc).__name__}): {exc}")
        return
    frame = pd.DataFrame({"score": scores,
                          "Actual outcome": np.where(labels == 1, "Payment difficulty (1)", "No difficulty (0)")})
    hist = (
        alt.Chart(frame)
        .transform_bin(["bin", "bin_end"], "score", bin=alt.Bin(maxbins=40))
        .transform_aggregate(count="count()", groupby=["bin", "bin_end", "Actual outcome"])
        .transform_joinaggregate(total="sum(count)", groupby=["Actual outcome"])
        .transform_calculate(share="datum.count / datum.total")
        .mark_bar(opacity=0.55, binSpacing=0)
        .encode(x=alt.X("bin:Q", bin="binned", title="Default Risk Score"), x2="bin_end:Q",
                y=alt.Y("share:Q", stack=None, title="Share of class", axis=alt.Axis(format="%")),
                color=alt.Color("Actual outcome:N", scale=alt.Scale(range=[sup.PALETTE["teal"], sup.PALETTE["red"]]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Actual outcome", alt.Tooltip("bin:Q", format=".2f", title="from"),
                         alt.Tooltip("bin_end:Q", format=".2f", title="to"), alt.Tooltip("share:Q", format=".1%")])
        .properties(height=260)
    )
    rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color=sup.PALETTE["navy"]).encode(x="x:Q")
    st.altair_chart(hist + rule, width="stretch")
    positive_rate = float(np.mean(labels == 1))
    st.caption(f"{labels.size:,} held-out applicants scored by the saved model. Each class is normalised to 100% "
               f"so the minority class ({positive_rate:.1%} of these applicants) remains visible; better separation "
               "means a better ranking model.")


# Shows dataset size, split, feature counts, model counts and the best saved ROC-AUC / PR-AUC.
# Also shows the comparison table and which artifacts are present on this machine.
def _dashboard_overview() -> None:
    prep = sup.preprocessing_metadata()
    train_meta = sup.training_metadata()
    pca_meta = sup.pca_metadata()
    comparison = sup.model_comparison()

    st.subheader("Dataset")
    if prep is None:
        st.warning("`data/processed/preprocessing_metadata.json` not found — dataset statistics unavailable.")
    else:
        train_rows = int(prep["train_rows"])
        val_rows = int(prep.get("val_rows", 0))
        test_rows = int(prep["test_rows"])
        numerical = prep.get("numerical_features", [])
        raw_features = len(numerical) - int("DAYS_EMPLOYED_IS_PLACEHOLDER" in numerical)
        raw_features += len(prep.get("categorical_features", []))
        cols = st.columns(4)
        cols[0].metric("Applicants", f"{train_rows + val_rows + test_rows:,}")
        split_note = (
            f"{val_rows:,} validation; {test_rows:,} held out for testing"
            if val_rows
            else f"{test_rows:,} held out for testing"
        )
        cols[1].metric("Training applicants", f"{train_rows:,}", split_note,
                       delta_color="off", delta_arrow="off")
        cols[2].metric("Raw input features", f"{raw_features}")
        cols[3].metric("Model features (encoded)", f"{int(prep['transformed_columns'])}")
        counts = (train_meta or {}).get("train_class_counts")
        if counts:
            pos, neg = int(counts.get("1", 0)), int(counts.get("0", 0))
            split_description = (
                "stratified 70/10/20 (train/validation/test)"
                if val_rows
                else "stratified 80/20 (train/test)"
            )
            st.caption(
                f"Training split default rate (TARGET = 1): **{pos / (pos + neg):.2%}** "
                f"({pos:,} of {pos + neg:,}). Split: {split_description}, "
                f"seed {prep.get('random_state')}. "
                f"TARGET = 1 means payment difficulties on early instalments — not necessarily a confirmed charge-off."
            )

    st.subheader("Models")
    trained = len((train_meta or {}).get("models", {})) + len((pca_meta or {}).get("models", {}))
    local = sorted(p.name for p in sup.MODELS_DIR.glob("*.joblib") if p.name != "pca.joblib")
    cols = st.columns(4)
    cols[0].metric("Models trained", trained if train_meta else "—",
                   help="Count from models/training_metadata.json and models/pca_training_metadata.json.")
    cols[1].metric("Model files available here", len(local))
    if comparison is not None:
        best_roc = comparison.sort_values("roc_auc", ascending=False).iloc[0]
        best_pr = comparison.sort_values("pr_auc", ascending=False).iloc[0]
        cols[2].metric("Best ROC-AUC", f"{best_roc['roc_auc']:.4f}", best_roc["Model"], delta_color="off", delta_arrow="off")
        cols[3].metric("Best PR-AUC", f"{best_pr['pr_auc']:.4f}", best_pr["Model"], delta_color="off", delta_arrow="off")
    if pca_meta:
        st.caption(
            f"PCA variants use {pca_meta.get('n_components')} components fitted on "
            f"{pca_meta.get('training_fit_size', 0):,} training rows, retaining "
            f"{pca_meta.get('explained_variance_ratio', 0):.2%} of variance."
        )

    if comparison is None:
        st.warning("`reports/model_comparison.csv` not found — run `python src/evaluate.py`.")
    else:
        st.markdown(
            f"**Best evaluated model:** {best_roc['Model']} — highest held-out ROC-AUC "
            f"({best_roc['roc_auc']:.4f}); highest PR-AUC: {best_pr['Model']} ({best_pr['pr_auc']:.4f}). "
            "Ranking uses threshold-independent metrics because the classes are imbalanced."
        )
        evaluated = f"{best_roc['model']}.joblib"
        if not (sup.MODELS_DIR / evaluated).exists():
            st.caption(f"`models/{evaluated}` is not present in this environment, so it cannot be used "
                       "for predictions here.")
        table = comparison.sort_values("roc_auc", ascending=False)[
            ["Model", "Variant", "roc_auc", "pr_auc", "recall", "precision", "f1"]
        ].rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall (default)",
                          "precision": "Precision (default)", "f1": "F1 (default)"})
        st.dataframe(
            table.style.format({c: "{:.4f}" for c in table.columns if c not in ("Model", "Variant")})
            .highlight_max(subset=["ROC-AUC", "PR-AUC"], color="#dbeafe"),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Held-out test set: {int(prep['test_rows']):,} applicants." if prep else "Held-out test set."
        )

    with st.expander("Artifact status"):
        rows = [("data/processed/preprocessor.joblib", (sup.PROCESSED_DIR / "preprocessor.joblib").exists())]
        for name in ["pca.joblib"] + [f"{m}{s}.joblib" for s in ("", "_pca") for m in
                                      ("decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost")]:
            rows.append((f"models/{name}", (sup.MODELS_DIR / name).exists()))
        status = pd.DataFrame(rows, columns=["Artifact", "Present"])
        status["Present"] = status["Present"].map({True: "✅ present", False: "❌ missing"})
        st.dataframe(status, hide_index=True, width="stretch")
        st.caption(
            "Model binaries are not committed to git (see .gitignore). Prediction pages need the "
            "preprocessor and at least one model file."
        )


# Creates a number input that starts empty, so a blank field means 'not provided'.
# Returns the typed number, or None when the user leaves it blank.
def _num(label: str, *, key: str, help: str | None = None, **kwargs: Any) -> float | None:
    return st.number_input(label, value=None, key=key, help=help, placeholder="Not provided", **kwargs)


# Creates a dropdown of the category values seen in training, plus 'Not provided'.
# Returns the chosen value, or None when the user picks 'Not provided'.
def _cat(predictor: RiskPredictor, column: str, label: str) -> str | None:
    options = [NOT_PROVIDED] + predictor.category_levels.get(column, [])
    choice = st.selectbox(label, options, key=f"sp_{column}")
    return None if choice == NOT_PROVIDED else choice


# Builds the Single Applicant page: the input form, prediction, explanation and report.
# Converts age and years employed into the dataset's day-based fields; blanks stay missing.
def page_single(predictor: RiskPredictor) -> None:
    sup.page_header("Single Applicant Prediction",
                    "Score one applicant with any trained model. Leave fields blank if unknown.")
    sup.show_load_warnings(predictor)

    med = predictor.numerical_medians

    # Builds the help text telling users which training median is used if a field is left blank.
    # Returns an empty string when no median is available for that column.
    def median_help(column: str, unit: str = "") -> str:
        value = med.get(column)
        return f"If left blank: imputed with the training median ({value:,.2f}{unit})." if value is not None else ""

    with st.form("single_applicant"):
        model_key = model_selector(predictor, "single_model")

        st.markdown("##### 💰 Loan and income")
        c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
        with c1:
            income = _num("Annual income (AMT_INCOME_TOTAL)", key="sp_income", min_value=0.0, step=1000.0,
                          help=median_help("AMT_INCOME_TOTAL"))
        with c2:
            credit = _num("Credit amount (AMT_CREDIT)", key="sp_credit", min_value=0.0, step=1000.0,
                          help=median_help("AMT_CREDIT"))
        with c3:
            annuity = _num("Loan annuity (AMT_ANNUITY)", key="sp_annuity", min_value=0.0, step=100.0,
                           help=median_help("AMT_ANNUITY"))
        with c4:
            goods = _num("Goods price (AMT_GOODS_PRICE)", key="sp_goods", min_value=0.0, step=1000.0,
                         help=median_help("AMT_GOODS_PRICE"))
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            contract = _cat(predictor, "NAME_CONTRACT_TYPE", "Contract type")
        with c2:
            suite = _cat(predictor, "NAME_TYPE_SUITE", "Accompanied by")

        st.markdown("##### 👤 Applicant")
        c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
        with c1:
            age = _num("Age (years) → DAYS_BIRTH", key="sp_age", min_value=18.0, max_value=100.0, step=1.0,
                       help="Converted to DAYS_BIRTH = −age × 365.25 (the dataset's encoding).")
        with c2:
            gender = _cat(predictor, "CODE_GENDER", "Gender (CODE_GENDER)")
        with c3:
            children = _num("Children (CNT_CHILDREN)", key="sp_children", min_value=0.0, step=1.0)
        with c4:
            family = _num("Family members (CNT_FAM_MEMBERS)", key="sp_family", min_value=1.0, step=1.0)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        with c1:
            family_status = _cat(predictor, "NAME_FAMILY_STATUS", "Family status")
        with c2:
            education = _cat(predictor, "NAME_EDUCATION_TYPE", "Education")

        st.markdown("##### 🏢 Employment")
        c1, c2 = st.columns([1, 1])
        with c1:
            employment_status = st.radio(
                "Employment record",
                ["Employed — enter duration", "No employment record (e.g. pensioner)", "Not provided"],
                index=2,
                key="sp_emp_status",
                help=(f"The dataset encodes 'no employment record' as DAYS_EMPLOYED = {EMPLOYMENT_PLACEHOLDER}; "
                      "the pipeline converts it to missing plus a flag, exactly as in training."),
            )
        with c2:
            years_employed = _num("Years employed → DAYS_EMPLOYED", key="sp_years_emp", min_value=0.0,
                                  max_value=60.0, step=0.5, help="Used only when 'Employed' is selected.")
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        with c1:
            income_type = _cat(predictor, "NAME_INCOME_TYPE", "Income type")
        with c2:
            occupation = _cat(predictor, "OCCUPATION_TYPE", "Occupation")
        with c3:
            organization = _cat(predictor, "ORGANIZATION_TYPE", "Employer organisation type")

        st.markdown("##### 📊 External credit scores")
        st.caption("Normalised scores from external data sources (0–1, higher = lower risk in the data). "
                   "They were the strongest predictors in training.")
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        with c1:
            ext1 = _num("EXT_SOURCE_1", key="sp_ext1", min_value=0.0, max_value=1.0, step=0.01, format="%.3f",
                        help=median_help("EXT_SOURCE_1"))
        with c2:
            ext2 = _num("EXT_SOURCE_2", key="sp_ext2", min_value=0.0, max_value=1.0, step=0.01, format="%.3f",
                        help=median_help("EXT_SOURCE_2"))
        with c3:
            ext3 = _num("EXT_SOURCE_3", key="sp_ext3", min_value=0.0, max_value=1.0, step=0.01, format="%.3f",
                        help=median_help("EXT_SOURCE_3"))

        st.markdown("##### 🏠 Housing and assets")
        c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
        with c1:
            housing = _cat(predictor, "NAME_HOUSING_TYPE", "Housing type")
        with c2:
            realty = _cat(predictor, "FLAG_OWN_REALTY", "Owns real estate (Y/N)")
        with c3:
            car = _cat(predictor, "FLAG_OWN_CAR", "Owns a car (Y/N)")
        with c4:
            car_age = _num("Car age, years (OWN_CAR_AGE)", key="sp_car_age", min_value=0.0, step=1.0)
        region_rating = st.select_slider(
            "Region rating (REGION_RATING_CLIENT)", options=["Not provided", 1, 2, 3], value="Not provided",
            key="sp_region", help="Home Credit's rating of the applicant's region (1–3).",
        )

        submitted = st.form_submit_button("Predict default risk", type="primary", width="stretch")

    if not submitted:
        stored = st.session_state.get("single_assessment")
        if stored and stored["model_key"] in {s.key for s in predictor.available_models()}:
            render_single_assessment(predictor, stored)
        else:
            st.info("Fill in what you know and press **Predict default risk**. Unknown fields are imputed "
                    "by the saved training pipeline — not guessed by the UI.")
        return

    days_employed: float | None = None
    if employment_status.startswith("Employed"):
        if years_employed is None:
            st.error("Enter the years employed, or choose another employment option.")
            return
        days_employed = -round(years_employed * DAYS_PER_YEAR)
    elif employment_status.startswith("No employment"):
        days_employed = float(EMPLOYMENT_PLACEHOLDER)

    record: dict[str, Any] = {
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": goods,
        "NAME_CONTRACT_TYPE": contract, "NAME_TYPE_SUITE": suite,
        "DAYS_BIRTH": -round(age * DAYS_PER_YEAR) if age is not None else None,
        "CODE_GENDER": gender, "CNT_CHILDREN": children, "CNT_FAM_MEMBERS": family,
        "NAME_FAMILY_STATUS": family_status, "NAME_EDUCATION_TYPE": education,
        "DAYS_EMPLOYED": days_employed, "NAME_INCOME_TYPE": income_type,
        "OCCUPATION_TYPE": occupation, "ORGANIZATION_TYPE": organization,
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
        "NAME_HOUSING_TYPE": housing, "FLAG_OWN_REALTY": realty, "FLAG_OWN_CAR": car,
        "OWN_CAR_AGE": car_age,
        "REGION_RATING_CLIENT": None if region_rating == "Not provided" else region_rating,
    }
    record = {k: (np.nan if v is None else v) for k, v in record.items()}
    provided = {k: v for k, v in record.items() if not pd.isna(v)}
    if not provided:
        st.error("Enter at least one applicant field before predicting.")
        return
    if credit is not None and annuity is not None and annuity > credit:
        st.warning("The annuity is larger than the credit amount — please double-check the inputs.")

    try:
        with st.spinner("Scoring applicant…"):
            result = predictor.predict_one(record, model_key)
    except (InputValidationError, ArtifactError) as exc:
        st.error(f"Prediction failed: {exc}")
        return
    except Exception as exc:  # e.g. a model incompatible with the installed libraries
        st.error(f"Prediction failed ({type(exc).__name__}): {exc}")
        return

    row = result.table.iloc[0]
    if row["status"] != "scored":
        st.error(f"The applicant could not be scored: {row['issues']}")
        return

    explanation, note = None, unavailable_reason(model_key)
    if note is None:
        try:
            with st.spinner("Explaining the score…"):
                explanation = explain_applicant(
                    predictor, model_key, pd.DataFrame([record]),
                    explainer=sup.tree_explainer(model_key), descriptions=sup.feature_descriptions(),
                )
        except ExplanationUnavailable as exc:
            note = str(exc)
        except Exception as exc:
            note = f"The explanation could not be computed ({type(exc).__name__}: {exc})."

    stored = {
        "model_key": model_key,
        "model_label": result.model.label,
        "score": float(row["default_risk_score"]),
        "flagged": int(row["predicted_class"]) == 1,
        "classification": row["risk_classification"],
        "provided": provided,
        "explanation": explanation,
        "explanation_note": note,
        "assessed_at": datetime.now(timezone.utc),
    }
    st.session_state["single_assessment"] = stored
    render_single_assessment(predictor, stored)


# Shows the last prediction: score, risk badge, the model's test metrics and score caveats.
# Kept in session state so it stays visible when the user ticks options or downloads.
def render_single_assessment(predictor: RiskPredictor, stored: dict[str, Any]) -> None:
    """Result, local explanation and report download for the last submitted applicant."""
    model_key = stored["model_key"]
    score, flagged, provided = stored["score"], stored["flagged"], stored["provided"]
    st.divider()
    st.subheader(f"Result — {stored['model_label']}")
    c1, c2, c3 = st.columns([1, 1.2, 1.4])
    with c1:
        st.metric("Default Risk Score", f"{score:.3f}")
        st.progress(min(max(score, 0.0), 1.0))
    with c2:
        st.markdown("**Risk classification**")
        css = "high" if flagged else "low"
        st.markdown(f'<span class="ra-badge {css}">{stored["classification"]}</span>', unsafe_allow_html=True)
        st.caption("Decision rule: model.predict() (score ≥ 0.5).")
    with c3:
        metrics = model_metrics_row(model_key)
        if metrics is not None:
            st.markdown("**How this model performed on the held-out test set**")
            st.markdown(
                f"- Caught **{metrics['recall']:.1%}** of applicants who had payment difficulties (recall)\n"
                f"- **{metrics['precision']:.1%}** of flagged applicants actually had difficulties (precision)\n"
                f"- ROC-AUC {metrics['roc_auc']:.3f} · PR-AUC {metrics['pr_auc']:.3f}"
            )

    st.markdown(SCORE_NOTE)
    n_inputs = len(predictor.input_columns)
    st.caption(
        f"{len(provided)} of {n_inputs} raw features were provided; the other {n_inputs - len(provided)} "
        "were treated as missing and handled by the saved training pipeline (median imputation with missing "
        "indicators for numbers, an explicit missing category for categories). Results with few inputs are "
        "dominated by these defaults."
    )
    with st.expander("Exact values sent to the model"):
        st.dataframe(pd.DataFrame({"feature": list(provided), "value": [str(v) for v in provided.values()]}),
                     hide_index=True, width="stretch")

    render_local_explanation(stored["explanation"], stored["explanation_note"])
    render_report_download(predictor, stored)


# Draws the SHAP waterfall: from the average model output, each feature pushes the score up/down.
# Shows the top 10 features plus one bar for all others, ending at this applicant's output.
def waterfall_chart(explanation: LocalExplanation, top_n: int = 10) -> alt.LayerChart:
    """Horizontal waterfall: base value -> top contributions -> other features -> applicant output."""
    contrib = explanation.contributions
    top = contrib.head(top_n)
    rest = float(pd.to_numeric(contrib.iloc[top_n:]["contribution"], errors="raise").sum())
    numeric_contributions = np.asarray(
        pd.to_numeric(top["contribution"], errors="raise"), dtype=np.float64
    )
    steps: list[tuple[str, float]] = [
        (str(feature), value)
        for feature, value in zip(
            top["feature"].tolist(), numeric_contributions.tolist()
        )
    ]
    if len(contrib) > top_n:
        steps.append((f"{len(contrib) - top_n} other features", rest))
    rows, running = [], float(explanation.base_value)
    for order, (label, value) in enumerate(steps):
        rows.append({"order": order, "step": label, "start": running, "end": running + value,
                     "contribution": value, "effect": "Raises risk" if value >= 0 else "Lowers risk"})
        running += value
    data = pd.DataFrame(rows)
    sort = data["step"].tolist()
    bars = (
        alt.Chart(data).mark_bar(height=16)
        .encode(
            y=alt.Y("step:N", sort=sort, title=None, axis=category_axis()),
            x=alt.X("start:Q", title=f"Model output ({explanation.scale})", scale=alt.Scale(zero=False)),
            x2="end:Q",
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                        range=[sup.PALETTE["red"], sup.PALETTE["teal"]]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["step", alt.Tooltip("contribution:Q", format="+.4f"),
                     alt.Tooltip("start:Q", format=".4f"), alt.Tooltip("end:Q", format=".4f")],
        )
    )
    marks = pd.DataFrame({"x": [explanation.base_value, explanation.output_value],
                          "label": ["Average model output", "This applicant"]})
    rules = alt.Chart(marks).mark_rule(strokeDash=[4, 3], color=sup.PALETTE["muted"]).encode(
        x="x:Q", tooltip=["label", alt.Tooltip("x:Q", format=".4f")])
    return (bars + rules).properties(height=32 * len(data) + 50)


# Shows the 'Why this score?' section: summary text, waterfall chart and contribution table.
# Shows an information message instead when no reliable explanation exists for the model.
def render_local_explanation(explanation: LocalExplanation | None, note: str | None) -> None:
    st.markdown("#### Why this score?")
    if explanation is None:
        st.info(note or "No local explanation is available for this model.")
        return
    contrib = explanation.contributions
    raising = contrib[contrib["contribution"] > 0].head(3)["feature"].tolist()
    lowering = contrib[contrib["contribution"] < 0].head(3)["feature"].tolist()
    st.markdown(
        f"Exact **Tree SHAP** explanation on the model's **{explanation.scale}** scale: starting from the "
        f"average model output (**{explanation.base_value:.4f}**), each feature pushes this applicant's output up "
        f"(raises risk) or down (lowers risk) to **{explanation.output_value:.4f}**."
        + (f"\n\n- Main factors **raising** risk: {', '.join(raising)}" if raising else "")
        + (f"\n- Main factors **lowering** risk: {', '.join(lowering)}" if lowering else "")
    )
    st.altair_chart(waterfall_chart(explanation), width="stretch")
    table = contrib.head(10).rename(columns={
        "feature": "Feature", "applicant_value": "Applicant value", "contribution": "Contribution",
        "direction": "Effect", "description": "Meaning"})
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Contribution": st.column_config.NumberColumn(format="%+.4f")})
    st.caption(
        "One-hot categories, missing-value indicators and the employment-placeholder flag are summed into their "
        "application field. Fields marked 'not provided (imputed)' contribute through the training-median / "
        "missing-category values the pipeline filled in, not through anything the applicant reported. "
        "Contributions explain this model's behaviour; they are not causal effects."
    )


# Shows the HTML and CSV report download buttons for the current assessment.
# Applicant input values are included only if the user ticks the checkbox.
def render_report_download(predictor: RiskPredictor, stored: dict[str, Any]) -> None:
    st.markdown("#### Assessment report")
    include_inputs = st.checkbox(
        "Include the entered applicant field values in the report", value=False, key="report_inputs",
        help="Off by default so the report carries no applicant data beyond the assessment itself.",
    )
    metrics = model_metrics_row(stored["model_key"])
    explanation: LocalExplanation | None = stored["explanation"]
    report = AssessmentReport(
        model_label=stored["model_label"],
        score=stored["score"],
        classification=stored["classification"],
        flagged=stored["flagged"],
        assessed_at=stored["assessed_at"],
        model_metrics=({k: float(metrics[k]) for k in ("roc_auc", "pr_auc", "recall", "precision", "f1")}
                       if metrics is not None else None),
        contributions=explanation.contributions if explanation else None,
        contribution_scale=explanation.scale if explanation else None,
        explanation_note=stored["explanation_note"],
        inputs=stored["provided"] if include_inputs else None,
        n_provided=len(stored["provided"]),
        n_features=len(predictor.input_columns),
    )
    stamp = stored["assessed_at"].strftime("%Y%m%d_%H%M%S")
    c1, c2 = st.columns(2)
    c1.download_button("Download report (HTML)", assessment_report.to_html(report).encode("utf-8"),
                       f"riskaegis_assessment_{stamp}.html", "text/html", type="primary",
                       width="stretch", on_click="ignore", key="report_html")
    c2.download_button("Download report (CSV)", assessment_report.to_csv(report).encode("utf-8"),
                       f"riskaegis_assessment_{stamp}.csv", "text/csv",
                       width="stretch", on_click="ignore", key="report_csv")


# Builds the Batch Prediction page: upload a CSV, check it, score valid rows, download results.
# Invalid rows are listed with reasons; TARGET and unknown columns are ignored.
def page_batch(predictor: RiskPredictor) -> None:
    sup.page_header("Batch Prediction",
                    "Upload a CSV of applicants (Home Credit application column names). TARGET is not required.")
    sup.show_load_warnings(predictor)

    with st.expander("CSV format"):
        st.markdown(
            f"- Columns are matched by the original dataset names (e.g. `AMT_CREDIT`, `EXT_SOURCE_2`, "
            f"`NAME_INCOME_TYPE`). The model uses **{len(predictor.input_columns)}** raw features; any that "
            "are absent are treated as missing and imputed by the saved pipeline.\n"
            f"- `{ID_COLUMN}` is optional and only carried through for traceability (never a model input).\n"
            "- `TARGET`, if present, is ignored. Unknown columns are ignored.\n"
            "- A row is rejected if a numeric column contains non-numeric text, or if it has no feature values.\n"
            "- `application_test.csv` from the Kaggle dataset can be uploaded directly."
        )
        template = pd.DataFrame(columns=[ID_COLUMN, *predictor.input_columns])
        st.download_button("Download empty CSV template", template.to_csv(index=False).encode("utf-8"),
                           "riskaegis_template.csv", "text/csv")

    uploaded = st.file_uploader("Applicant CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file to begin.")
        return
    try:
        data = pd.read_csv(io.BytesIO(uploaded.getvalue()), low_memory=False)
    except Exception as exc:
        st.error(f"Could not read the file as CSV: {exc}")
        return

    try:
        _, report = predictor.validate(data)
    except InputValidationError as exc:
        st.error(f"Invalid file: {exc}")
        return
    except Exception as exc:
        st.error(f"Could not validate the file ({type(exc).__name__}): {exc}")
        return

    st.subheader("Validation")
    cols = st.columns(4)
    cols[0].metric("Rows", f"{report.n_rows:,}")
    cols[1].metric("Valid rows", f"{report.n_valid:,}")
    cols[2].metric("Recognised features", f"{len(report.recognized_columns)} / {len(predictor.input_columns)}")
    cols[3].metric("Absent features (imputed)", f"{len(report.missing_columns)}")
    if report.row_errors:
        st.warning(f"{len(report.row_errors):,} row(s) are invalid and will not be scored (reasons in the results).")
    else:
        st.success("All rows passed validation.")
    if report.dropped_columns:
        st.caption("Ignored by design: " + ", ".join(f"`{c}`" for c in report.dropped_columns)
                   + " (TARGET is never used; the employment flag is re-derived).")
    if report.ignored_columns:
        with st.expander(f"{len(report.ignored_columns)} unrecognised column(s) ignored"):
            st.write(", ".join(report.ignored_columns))
    if report.missing_columns:
        with st.expander(f"{len(report.missing_columns)} training feature(s) absent — treated as missing"):
            st.write(", ".join(report.missing_columns))
    if report.unseen_categories:
        with st.expander("Category values not seen in training (encoded like any unseen value: all-zero)"):
            for column, values in report.unseen_categories.items():
                st.write(f"**{column}**: {', '.join(values[:20])}{' …' if len(values) > 20 else ''}")
    if report.n_valid == 0:
        st.error("No valid rows to score.")
        return

    model_key = model_selector(predictor, "batch_model")
    # Keyed on file content, so re-uploading an edited file never shows stale results.
    content_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
    state_key = f"batch::{content_hash}::{model_key}"
    if st.button("Score applicants", type="primary"):
        try:
            with st.spinner(f"Scoring {report.n_valid:,} applicants…"):
                st.session_state["batch_result"] = (state_key, predictor.predict(data, model_key))
        except (InputValidationError, ArtifactError) as exc:
            st.error(f"Prediction failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Prediction failed ({type(exc).__name__}): {exc}")
            return

    stored = st.session_state.get("batch_result")
    if not stored or stored[0] != state_key:
        return
    result = stored[1]
    table = result.table
    scored = table[table["status"] == "scored"]

    st.subheader(f"Results — {result.model.label}")
    cols = st.columns(4)
    cols[0].metric("Scored applicants", f"{len(scored):,}")
    flagged = int((scored["predicted_class"] == 1).sum())
    cols[1].metric("Flagged as high risk", f"{flagged:,}", f"{flagged / max(len(scored), 1):.1%} of scored",
                   delta_color="off", delta_arrow="off")
    cols[2].metric("Median risk score", f"{scored['default_risk_score'].median():.3f}")
    cols[3].metric("Invalid rows", f"{len(table) - len(scored):,}")

    hist = (
        alt.Chart(scored[["default_risk_score"]])
        .mark_bar(color=sup.PALETTE["blue"])
        .encode(x=alt.X("default_risk_score:Q", bin=alt.Bin(maxbins=40), title="Default Risk Score"),
                y=alt.Y("count():Q", title="Applicants"))
        .properties(height=220, title="Score distribution")
    )
    rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color=sup.PALETTE["red"], strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(hist + rule, width="stretch")

    st.dataframe(
        table,
        hide_index=True, width="stretch", height=380,
        column_config={
            "default_risk_score": st.column_config.ProgressColumn(
                "Default Risk Score", format="%.4f", min_value=0.0, max_value=1.0),
            "predicted_class": st.column_config.NumberColumn("Predicted class"),
        },
    )
    st.download_button(
        "Download predictions (CSV)", table.to_csv(index=False).encode("utf-8"),
        f"riskaegis_predictions_{result.model.key}.csv", "text/csv", type="primary",
    )
    st.caption(SCORE_NOTE)


# Builds the Model Comparison page from saved reports: metrics, charts, ablation and errors.
# No metrics are calculated here; everything comes from the reports/ folder.
def page_comparison() -> None:
    sup.page_header("Model Comparison",
                    "Held-out test-set results from reports/model_comparison.csv (no metrics are computed here).")
    show_saved_results_notice()
    data = sup.model_comparison()
    if data is None:
        st.warning("`reports/model_comparison.csv` not found. Run `python src/evaluate.py`.")
        return

    view = data[["Model", "Variant", "roc_auc", "pr_auc", "recall", "precision", "f1", "accuracy"]].rename(
        columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall", "precision": "Precision",
                 "f1": "F1", "accuracy": "Accuracy"})
    st.dataframe(
        view.sort_values("ROC-AUC", ascending=False).style
        .format({c: "{:.4f}" for c in view.columns if c not in ("Model", "Variant")})
        .background_gradient(subset=["ROC-AUC", "PR-AUC"], cmap="Blues"),
        hide_index=True, width="stretch",
    )
    majority = majority_class_accuracy()
    baseline_text = (
        f"below the {majority:.1%} obtained by predicting 'no default' for every test applicant"
        if majority is not None else "below the accuracy of always predicting 'no default'"
    )
    st.caption(
        "Recall, precision, F1 and accuracy refer to the default class (TARGET = 1) at the explicit ≥0.5 "
        "probability threshold "
        f"rule. Class re-weighting trades accuracy for recall, so accuracy is {baseline_text} — ROC-AUC and "
        "PR-AUC are the primary comparison metrics."
    )

    c1, c2 = st.columns(2)
    c1.altair_chart(bar_chart(data, "roc_auc", "ROC-AUC"), width="stretch")
    c2.altair_chart(bar_chart(data, "pr_auc", "PR-AUC"), width="stretch")

    st.subheader("Recall vs precision (default class)")
    long = data.melt(id_vars=["Model", "Variant"], value_vars=["recall", "precision"],
                     var_name="Metric", value_name="Value")
    long["Metric"] = long["Metric"].str.title()
    order = data.sort_values("recall", ascending=False)["Model"].tolist()
    chart = (
        alt.Chart(long).mark_bar()
        .encode(
            y=alt.Y("Model:N", sort=order, title=None, axis=category_axis()),
            x=alt.X("Value:Q", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("Metric:N", scale=alt.Scale(range=[sup.PALETTE["teal"], sup.PALETTE["navy"]]),
                            legend=alt.Legend(orient="bottom", title=None)),
            yOffset="Metric:N",
            tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".4f")],
        )
        .properties(height=52 * len(data))
    )
    st.altair_chart(chart, width="stretch")

    st.subheader("Baseline vs PCA-50")
    pivot = data.pivot_table(index="Algorithm", columns="Variant", values=["roc_auc", "pr_auc"])
    if {"Baseline", "PCA-50"}.issubset(set(data["Variant"])):
        delta = pd.DataFrame({
            "ROC-AUC baseline": pivot[("roc_auc", "Baseline")],
            "ROC-AUC PCA": pivot[("roc_auc", "PCA-50")],
            "Δ ROC-AUC": pivot[("roc_auc", "PCA-50")] - pivot[("roc_auc", "Baseline")],
            "PR-AUC baseline": pivot[("pr_auc", "Baseline")],
            "PR-AUC PCA": pivot[("pr_auc", "PCA-50")],
            "Δ PR-AUC": pivot[("pr_auc", "PCA-50")] - pivot[("pr_auc", "Baseline")],
        }).reset_index()
        st.dataframe(
            delta.style.format({c: "{:+.4f}" if c.startswith("Δ") else "{:.4f}" for c in delta.columns[1:]}),
            hide_index=True, width="stretch",
        )
        worse = int((delta["Δ ROC-AUC"] < 0).sum())
        st.caption(f"PCA lowered ROC-AUC for {worse} of {len(delta)} algorithms in these results.")
    else:
        st.info("Baseline and PCA results are not both available.")

    _ablation_section()

    errors = sup.error_summary()
    if errors is not None:
        st.subheader("Errors on the test set")
        errors = errors.assign(Model=errors["model"].map(model_display_name))
        st.dataframe(
            errors[["Model", "true_positives", "false_negatives_missed_defaults", "false_positives",
                    "true_negatives", "false_positive_rate"]]
            .rename(columns={"true_positives": "Defaults caught", "false_negatives_missed_defaults": "Defaults missed",
                             "false_positives": "False alarms", "true_negatives": "Correct approvals",
                             "false_positive_rate": "False-alarm rate"})
            .style.format({"False-alarm rate": "{:.2%}", "Defaults caught": "{:,}", "Defaults missed": "{:,}",
                           "False alarms": "{:,}", "Correct approvals": "{:,}"}),
            hide_index=True, width="stretch",
        )

    _error_segment_section()

    images = sorted(sup.EVALUATION_DIR.glob("*_confusion_matrix.png"))
    if images:
        st.subheader("Confusion matrices")
        names = {p.name.removesuffix("_confusion_matrix.png"): p for p in images}
        pick = st.selectbox("Model", list(names), format_func=model_display_name, key="cm_model")
        st.image(str(names[pick]), width=420)


SEGMENT_METRICS = {
    "false_negative_rate": "Missed-default rate (FN rate)",
    "false_positive_rate": "False-alarm rate (FP rate)",
    "error_rate": "Overall error rate",
}


# Shows error analysis per applicant segment, with segment, error-measure and model selectors.
# Also shows the saved error plot and the cross-model missed-default overlap table.
def _error_segment_section() -> None:
    """Selected analysis E: committed segment error rates from src/analysis/error_analysis.py."""
    segments = sup.error_segments()
    st.subheader("Error analysis by applicant segment")
    if segments is None:
        st.info("`reports/analysis/error_rates_by_segment.csv` not found. Run "
                "`python src/analysis/error_analysis.py`.")
        return
    segments = segments.assign(Model=segments["model"].map(model_display_name))
    c1, c2, c3 = st.columns(3)
    with c1:
        segment = st.selectbox("Segment", sorted(segments["segment"].unique()), key="err_segment",
                               help="Numeric features are split into held-out quartiles (Q1 = lowest values).")
    with c2:
        metric = st.selectbox("Error measure", list(SEGMENT_METRICS),
                              format_func=lambda key: SEGMENT_METRICS[key],
                              key="err_metric")
    with c3:
        variants = st.multiselect("Models", sorted(segments["Model"].unique(), key=lambda m: ("PCA" in m, m)),
                                  default=[m for m in segments["Model"].unique() if "PCA" not in m],
                                  key="err_models")
    view = segments[(segments["segment"] == segment) & segments["Model"].isin(variants)]
    if view.empty:
        st.info("Select at least one model.")
        return
    chart = (
        alt.Chart(view).mark_bar()
        .encode(
            x=alt.X("segment_value:N", title=segment, sort=sorted(view["segment_value"].unique()), axis=alt.Axis(labelAngle=0)),
            xOffset="Model:N",
            y=alt.Y(f"{metric}:Q", title=SEGMENT_METRICS[metric], axis=alt.Axis(format="%")),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "segment_value", alt.Tooltip(f"{metric}:Q", format=".1%"),
                     alt.Tooltip("rows:Q", format=","), alt.Tooltip("missed_defaults:Q", format=","),
                     alt.Tooltip("false_positives:Q", format=",")],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "From reports/analysis/error_rates_by_segment.csv (held-out test set, each estimator's native "
        "`predict()` hard-label rule). "
        "These are descriptive error rates: small segments can be unstable (hover for row counts), and they are "
        "not a causal or fairness assessment."
    )
    with st.expander("Segment table"):
        st.dataframe(
            view[["Model", "segment_value", "rows", "error_rate", "false_positive_rate", "false_negative_rate",
                  "missed_defaults", "false_positives"]].rename(columns={"segment_value": segment}),
            hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="percent")
                           for c in ("error_rate", "false_positive_rate", "false_negative_rate")},
        )
    plot = sup.ANALYSIS_DIR / "error_counts_by_model.png"
    if plot.exists():
        with st.expander("Saved plot: false positives vs missed defaults by model"):
            st.image(str(plot), width="stretch")
    overlap = sup.false_negative_overlap()
    if overlap is not None:
        st.subheader("Cross-model missed-default overlap")
        st.dataframe(
            overlap.sort_values("shared_missed_defaults", ascending=False),
            hide_index=True,
            width="stretch",
        )
        overlap_plot = sup.ANALYSIS_DIR / "false_negative_overlap.png"
        if overlap_plot.exists():
            st.image(str(overlap_plot), width="stretch")
        st.caption(
            "Pairwise intersection and Jaccard similarity of each model's false-negative "
            "set on the same held-out applicants."
        )


# Shows how much ROC-AUC each model loses when a feature or PCA component group is removed.
# Reads the saved feature_ablation.csv for the selected model.
def _ablation_section() -> None:
    """Show the selected feature/component ablation analysis and its outputs."""
    data = sup.feature_ablation()
    st.subheader("Feature and PCA ablation")
    if data is None:
        st.info(
            "`reports/analysis/feature_ablation.csv` is unavailable. Run "
            "`python src/analysis/ablation.py`."
        )
        return
    models = sorted(data["model"].unique(), key=lambda name: (name.endswith("_pca"), name))
    default = models.index("xgboost") if "xgboost" in models else 0
    model_name = st.selectbox(
        "Ablation model", models, index=default,
        format_func=lambda value: model_display_name(value),
        key="ablation_model",
    )
    subset = data[(data["model"] == model_name) & (data["ablation"] != "full_input")].copy()
    if subset.empty:
        st.info("No ablation groups were saved for this model.")
        return
    chart = (
        alt.Chart(subset, title="ROC-AUC change from full input")
        .mark_bar()
        .encode(
            y=alt.Y("ablation:N", sort="-x", title=None, axis=category_axis()),
            x=alt.X("roc_auc_change_from_full:Q", title="ROC-AUC change"),
            color=alt.Color("ablation_type:N", legend=alt.Legend(title="Method")),
            tooltip=[
                "ablation",
                "ablation_type",
                alt.Tooltip("roc_auc_change_from_full:Q", format=".4f"),
                alt.Tooltip("pr_auc:Q", format=".4f"),
                alt.Tooltip("class_1_recall:Q", format=".4f"),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(
        subset[
            [
                "ablation",
                "removed_columns",
                "roc_auc",
                "roc_auc_change_from_full",
                "pr_auc",
                "f1",
                "class_1_recall",
            ]
        ].rename(
            columns={
                "ablation": "Feature/component group",
                "removed_columns": "Columns",
                "roc_auc": "ROC-AUC",
                "roc_auc_change_from_full": "ROC-AUC change",
                "pr_auc": "PR-AUC",
                "f1": "F1",
                "class_1_recall": "Class-1 recall",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Baseline features are replaced by training-column means; PCA components are "
        "permuted across held-out rows. Metrics use each estimator's default hard-label "
        "rule. See `reports/analysis/analysis_findings.md` for interpretations."
    )


# Builds the Explainability page: SHAP and native importance charts, plots and tables per model.
# Warns when saved SHAP values look unreliable and explains what PCA component names mean.
def page_explainability() -> None:
    sup.page_header("Model Explainability",
                    "Saved SHAP and native feature-importance results from src/analysis/explainability.py.")
    show_saved_results_notice()
    data = sup.feature_explanations()
    if data is None:
        st.warning("`reports/analysis/feature_explanations.csv` not found. Run "
                   "`python src/analysis/explainability.py` to generate explanations.")
        return

    models = sorted(data["model"].unique(), key=lambda k: (k.endswith("_pca"), k))
    default = models.index("xgboost") if "xgboost" in models else 0
    key = st.selectbox("Model", models, index=default, format_func=model_display_name, key="xai_model")
    subset = data[data["model"] == key].copy()
    subset["Feature"] = subset["feature"].map(sup.clean_feature_name)
    sample_rows = int(subset["sample_rows"].iloc[0]) if "sample_rows" in subset else None
    background_rows = int(subset["background_rows"].iloc[0]) if "background_rows" in subset else None
    explanation_scale = (
        str(subset["explanation_scale"].iloc[0])
        if "explanation_scale" in subset
        else "not recorded"
    )
    top_n = st.slider("Features to show", 5, 30, 15)

    sample_text = (f"a stratified sample of **{sample_rows} held-out applicants** (small sample — treat "
                   "rankings as indicative)" if sample_rows else "a held-out sample")
    background_text = (
        f" Background: **{background_rows} training applicants**, separate from the explained rows."
        if background_rows
        else ""
    )
    st.info(
        f"SHAP values were computed on {sample_text}.{background_text} "
        f"The output scale for this model is **{explanation_scale}**; compare feature rankings, "
        "not SHAP magnitudes, across model families."
    )
    if isinstance(key, str) and key.endswith("_pca"):
        st.caption("PCA models use principal components (PC_01 …), which mix many original variables; their "
                   "explanations do not map to individual applicant fields.")
    shap_max = subset["mean_abs_shap"].abs().max()
    shap_reliable = bool(np.isfinite(shap_max) and shap_max < 100)
    if not shap_reliable:
        st.warning(
            f"The saved SHAP magnitudes for this model are numerically implausible (max mean |SHAP| ≈ {shap_max:.3g}), "
            "so the SHAP chart is hidden. (AdaBoost is explained with approximate Kernel SHAP in "
            "src/analysis/explainability.py.) Rely on the native feature importance below instead."
        )

    c1, c2 = st.columns(2)
    for column, metric, title, ok in (
        (c1, "mean_abs_shap", "Mean |SHAP value|", shap_reliable),
        (c2, "model_feature_importance", "Native model importance", True),
    ):
        with column:
            top = subset.nlargest(top_n, metric)
            if not ok or top[metric].abs().sum() == 0:
                st.markdown(f"**{title}**")
                st.caption("Not available / not reliable for this model.")
                continue
            chart = (
                alt.Chart(top, title=title).mark_bar(color=sup.PALETTE["blue"] if "shap" in metric else sup.PALETTE["teal"])
                .encode(y=alt.Y("Feature:N", sort="-x", title=None, axis=category_axis()), x=alt.X(f"{metric}:Q", title=None),
                        tooltip=["Feature", alt.Tooltip(f"{metric}:Q", format=".5f")])
                .properties(height=24 * len(top) + 30)
            )
            st.altair_chart(chart, width="stretch")

    image = sup.ANALYSIS_DIR / f"{key}_shap_summary.png"
    with st.expander("Saved SHAP summary plot", expanded=False):
        if image.exists():
            st.image(str(image), width="stretch")
        else:
            st.caption(f"`{sup.relative(image)}` is not available.")

    pdp_image = sup.ANALYSIS_DIR / f"{key}_pdp_ice.png"
    with st.expander("How feature changes affect predicted default scores (PDP and ICE)"):
        if pdp_image.exists():
            st.image(str(pdp_image), width="stretch")
            st.caption(
                "Curves show class-1 predict_proba responses over selected held-out feature "
                "ranges; ICE lines are individual applicants and the PDP is their average."
            )
        else:
            st.info(
                "PDP/ICE plots are unavailable. Run `python src/analysis/explainability.py`."
            )

    with st.expander("Full explanation table"):
        st.dataframe(
            subset.sort_values("mean_abs_shap", ascending=False)[["Feature", "mean_abs_shap", "model_feature_importance"]],
            hide_index=True, width="stretch",
        )

    baseline = data[~data["model"].str.endswith("_pca")]
    if not baseline.empty:
        st.subheader("Top features across baseline models (native importance)")
        baseline = baseline.assign(Feature=baseline["feature"].map(sup.clean_feature_name),
                                   Model=baseline["model"].map(model_display_name))
        baseline["Rank"] = baseline.groupby("model")["model_feature_importance"].rank(ascending=False, method="first")
        top_rows = baseline[baseline["Rank"] <= 10]
        st.dataframe(
            top_rows.pivot_table(index="Rank", columns="Model", values="Feature", aggfunc="first"),
            width="stretch",
        )
        st.caption("Rank 1 = most important feature for that model.")


HELDOUT_SOURCE = "Saved held-out test set"
UPLOAD_SOURCE = "Upload applicant CSV"


# Scores an uploaded CSV for the policy simulator and keeps its TARGET labels if all are 0/1.
# Returns (scores, labels or None), or None if no usable file has been uploaded yet.
def _policy_upload_scores(predictor: RiskPredictor, model_key: str) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Scores (and TARGET labels if fully valid) for an uploaded CSV; None if nothing usable yet."""
    uploaded = st.file_uploader("Applicant CSV (include TARGET for labelled policy metrics)", type=["csv"],
                                key="policy_upload")
    if uploaded is None:
        st.info("Upload a CSV in the Home Credit application format. With a `TARGET` column (0/1) the page "
                "also shows the confusion matrix, precision/recall/F1 and costs.")
        return None
    key = f"policy::{hashlib.sha256(uploaded.getvalue()).hexdigest()}::{model_key}"
    cached = st.session_state.get("policy_upload_result")
    if not cached or cached[0] != key:
        try:
            data = pd.read_csv(io.BytesIO(uploaded.getvalue()), low_memory=False)
            with st.spinner("Scoring uploaded applicants…"):
                result = predictor.predict(data, model_key)
        except (InputValidationError, ArtifactError) as exc:
            st.error(f"Could not score the file: {exc}")
            return None
        except Exception as exc:
            st.error(f"Could not score the file ({type(exc).__name__}): {exc}")
            return None
        scored = result.table["status"].to_numpy() == "scored"
        labels, label_note = None, None
        target_col = next((c for c in data.columns if str(c).strip() == "TARGET"), None)
        if target_col is not None:
            target = pd.to_numeric(data[target_col], errors="coerce").to_numpy()[scored]
            if np.isin(target, (0, 1)).all():
                labels = target.astype(int)
            else:
                label_note = "TARGET contains values other than 0/1 (or blanks) in scored rows, so it was not used."
        cached = (key, result.table["default_risk_score"].to_numpy()[scored], labels,
                  int((~scored).sum()), label_note)
        st.session_state["policy_upload_result"] = cached
    _, scores, labels, n_invalid, label_note = cached
    if n_invalid:
        st.warning(f"{n_invalid:,} invalid row(s) were excluded (see the Batch Prediction page for reasons).")
    if label_note:
        st.warning(label_note)
    if scores.size == 0:
        st.error("No valid rows to simulate.")
        return None
    return scores, labels


# Builds the 2x2 confusion matrix table for the chosen threshold, coloured by error type.
# Rows are the actual outcome; columns are the approve / decline decision.
def confusion_table(outcome: policy.ThresholdOutcome) -> Any:
    """2x2 confusion matrix (rows: actual outcome, columns: policy decision), colour-coded by error type."""
    table = pd.DataFrame(
        {"Approved": [outcome.tn, outcome.fn], "Declined": [outcome.fp, outcome.tp]},
        index=pd.Index(["No difficulty (0)", "Payment difficulty (1)"], name="Actual outcome"),
    )
    colours = pd.DataFrame(
        {"Approved": ["background-color: #dbeafe", "background-color: #fecaca"],
         "Declined": ["background-color: #fde68a", "background-color: #dbeafe"]},
        index=table.index,
    )
    return table.style.format("{:,}").apply(lambda _: colours, axis=None)


# Builds the Risk Policy Simulator: threshold slider, confusion matrix and cost comparison.
# Uses the saved held-out test set or an uploaded CSV; costs are relative units, not money.
def page_policy(predictor: RiskPredictor) -> None:
    sup.page_header("Risk Policy Simulator",
                    "Explore approval thresholds and a cost-sensitive lending trade-off on labelled applicants.")
    sup.show_load_warnings(predictor)

    c1, c2 = st.columns([1, 1])
    with c1:
        model_key = model_selector(predictor, "policy_model")
    heldout_ok, heldout_reason = predictor.heldout_available(model_key)
    with c2:
        source = st.radio("Applicants", [HELDOUT_SOURCE, UPLOAD_SOURCE], horizontal=True, key="policy_source",
                          index=0 if heldout_ok else 1)

    if source == HELDOUT_SOURCE:
        if not heldout_ok:
            st.warning(f"{heldout_reason}. Run the README pipeline to create them, or upload a labelled CSV.")
            return
        try:
            labels, scores = sup.heldout_scores(model_key)
        except Exception as exc:
            st.error(f"Could not score the held-out test set ({type(exc).__name__}): {exc}")
            return
        st.caption(
            f"Retrospective analysis on the saved held-out test split ({labels.size:,} applicants). The same split "
            "was used for the reported model comparison, so treat results as indicative, not as an independent "
            "validation of a chosen threshold."
        )
    else:
        loaded = _policy_upload_scores(predictor, model_key)
        if loaded is None:
            return
        scores, labels = loaded

    st.markdown("##### Policy settings")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        threshold = st.slider("Decline applicants with Default Risk Score ≥", 0.0, 1.0, 0.5, 0.01,
                              key="policy_threshold",
                              help=                              "0.50 approximates the model's default rule; exact probability ties may follow estimator-specific handling.")
    with c2:
        cost_fn = st.number_input("Cost of a missed default (FN)", min_value=0.0, value=10.0, step=1.0,
                                  key="policy_cost_fn")
    with c3:
        cost_fp = st.number_input("Cost of a wrongly declined applicant (FP)", min_value=0.0, value=1.0,
                                  step=0.5, key="policy_cost_fp")
    with st.expander("Assumptions behind the default 10 : 1 cost ratio"):
        st.markdown(
            "- Approving an applicant who then has payment difficulties (**false negative**) is assumed to cost "
            "**10×** as much as declining a creditworthy applicant (**false positive**). It reflects lost principal "
            "and collection costs against the lost margin on one good loan. It is an **illustrative assumption**, "
            "not a measured figure.\n"
            "- Costs are **relative cost units** applied to counts of applicants. They are **not actual financial "
            "losses**: loan sizes, recoveries and interest are not modelled.\n"
            "- Scores are uncalibrated model scores (class-weighted training), so thresholds are cut-offs on a "
            "ranking, not probability levels.\n"
            "- TARGET = 1 means payment difficulties on early instalments, not necessarily a loss-making default."
        )

    outcome = policy.threshold_outcome(scores, threshold, labels)
    st.markdown("##### Decisions at this threshold")
    cols = st.columns(4)
    cols[0].metric("High risk — declined", f"{outcome.high_risk:,}", f"{outcome.high_risk / outcome.n:.1%} of applicants",
                   delta_color="off", delta_arrow="off")
    cols[1].metric("Low risk — approved", f"{outcome.low_risk:,}", f"{outcome.low_risk / outcome.n:.1%} of applicants",
                   delta_color="off", delta_arrow="off")

    if labels is None:
        cols[2].metric("Applicants", f"{outcome.n:,}")
        st.info("No usable `TARGET` labels, so the confusion matrix, precision/recall/F1 and costs cannot be "
                "computed. Only the classification counts are shown.")
        hist = (alt.Chart(pd.DataFrame({"score": scores})).mark_bar(color=sup.PALETTE["blue"])
                .encode(x=alt.X("score:Q", bin=alt.Bin(maxbins=40), title="Default Risk Score"),
                        y=alt.Y("count():Q", title="Applicants")).properties(height=220))
        rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(color=sup.PALETTE["red"]).encode(x="x:Q")
        st.altair_chart(hist + rule, width="stretch")
        return

    if outcome.fn is None or outcome.fp is None:
        raise RuntimeError("Labeled applicants did not produce confusion-matrix counts")

    cols[2].metric("Recall (defaults caught)", f"{outcome.recall:.1%}")
    cols[3].metric("Precision", f"{outcome.precision:.1%}",
                   help="Share of declined applicants who actually had payment difficulties.")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("**Confusion matrix** (rows: actual outcome · columns: policy decision)")
        st.dataframe(confusion_table(outcome), width="stretch")
        st.caption("Blue = correct decision · Amber = creditworthy applicant declined (FP) · "
                   "Red = applicant with payment difficulties approved (FN)")
    with c2:
        st.metric("F1-score (default class)", f"{outcome.f1:.3f}")
        st.metric("False-alarm rate", f"{outcome.false_positive_rate:.1%}")
        st.caption(f"{outcome.fn:,} missed defaults · {outcome.fp:,} creditworthy applicants declined")

    st.markdown("##### Cost-sensitive comparison")
    sweep = policy.threshold_sweep(scores, labels, cost_fn, cost_fp)
    best = policy.optimal_threshold(sweep)
    current_cost = policy.policy_cost(outcome.fn, outcome.fp, cost_fn, cost_fp)
    references = policy.reference_policies(labels, cost_fn, cost_fp)
    approve_all = float(references.loc[references["policy"] == "Approve everyone", "cost"].iloc[0])
    model_rule = policy.threshold_outcome(scores, 0.5, labels)
    if model_rule.fn is None or model_rule.fp is None:
        raise RuntimeError("Labeled applicants did not produce default-rule confusion counts")

    cols = st.columns(4)
    cols[0].metric("Cost at threshold", f"{current_cost:,.0f}",
                   f"{current_cost / outcome.n:.3f} per applicant", delta_color="off", delta_arrow="off")
    cols[1].metric("Lowest-cost threshold", f"{best['threshold']:.2f}",
                   f"cost {best['cost']:,.0f}; approves {best['approval_rate']:.1%}", delta_color="off", delta_arrow="off")
    cols[2].metric("vs. approving everyone", f"{approve_all:,.0f}",
                   (f"{(approve_all - current_cost) / approve_all:.1%} lower at threshold"
                    if approve_all and current_cost <= approve_all
                    else f"{(current_cost - approve_all) / approve_all:.1%} higher at threshold"
                    if approve_all else "no defaults in data"), delta_color="off", delta_arrow="off")
    cols[3].metric("Model's 0.5 rule", f"{policy.policy_cost(model_rule.fn, model_rule.fp, cost_fn, cost_fp):,.0f}",
                   f"approves {model_rule.low_risk / model_rule.n:.1%}", delta_color="off", delta_arrow="off")

    long = sweep.melt(id_vars="threshold", value_vars=["cost_per_applicant"], value_name="value")
    cost_line = (alt.Chart(long).mark_line(color=sup.PALETTE["navy"], strokeWidth=2.5)
                 .encode(x=alt.X("threshold:Q", title="Threshold"),
                         y=alt.Y("value:Q", title="Relative cost per applicant"),
                         tooltip=[alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("value:Q", format=".4f")]))
    marks = pd.DataFrame({"x": [threshold, float(best["threshold"])],
                          "label": ["Selected threshold", "Lowest-cost threshold"]})
    marker = (alt.Chart(marks).mark_rule(strokeDash=[5, 3], strokeWidth=2)
              .encode(x="x:Q",
                      color=alt.Color("label:N", scale=alt.Scale(domain=["Selected threshold", "Lowest-cost threshold"],
                                                                 range=[sup.PALETTE["red"], sup.PALETTE["teal"]]),
                                      legend=alt.Legend(orient="bottom", title=None)),
                      tooltip=["label", alt.Tooltip("x:Q", format=".2f")]))
    rates = sweep.melt(id_vars="threshold", value_vars=["recall", "precision", "approval_rate"],
                       var_name="metric", value_name="value")
    rates["metric"] = rates["metric"].map({"recall": "Recall", "precision": "Precision", "approval_rate": "Approval rate"})
    rate_lines = (alt.Chart(rates).mark_line()
                  .encode(x=alt.X("threshold:Q", title="Threshold"),
                          y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
                          color=alt.Color("metric:N",
                                          scale=alt.Scale(domain=["Recall", "Precision", "Approval rate"],
                                                          range=[sup.PALETTE["blue"], sup.PALETTE["amber"], sup.PALETTE["navy"]]),
                                          legend=alt.Legend(orient="bottom", title=None)),
                          tooltip=["metric", alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("value:Q", format=".1%")]))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Relative cost per applicant by threshold** (FN : FP = {cost_fn:g} : {cost_fp:g})")
        st.altair_chart((cost_line + marker).properties(height=280), width="stretch")
    with c2:
        st.markdown("**Recall, precision and approval rate by threshold**")
        # Threshold markers use the same colours as the cost chart's legend, so no second legend here.
        unlabelled_marker = marker.encode(color=alt.Color(
            "label:N", legend=None, scale=alt.Scale(domain=["Selected threshold", "Lowest-cost threshold"],
                                                    range=[sup.PALETTE["red"], sup.PALETTE["teal"]])))
        st.altair_chart((rate_lines + unlabelled_marker).resolve_scale(color="independent").properties(height=280),
                        width="stretch")

    st.markdown("##### How the lowest-cost threshold moves with the cost ratio")
    sensitivity = policy.cost_ratio_sensitivity(scores, labels)
    st.dataframe(
        sensitivity.rename(columns={"cost_ratio_fn_to_fp": "FN : FP cost", "optimal_threshold": "Lowest-cost threshold",
                                    "approval_rate": "Approval rate", "recall": "Recall", "precision": "Precision",
                                    "cost_per_applicant": "Cost per applicant"}),
        hide_index=True, width="stretch",
        column_config={"Lowest-cost threshold": st.column_config.NumberColumn(format="%.2f"),
                       "Approval rate": st.column_config.NumberColumn(format="percent"),
                       "Recall": st.column_config.NumberColumn(format="percent"),
                       "Precision": st.column_config.NumberColumn(format="percent"),
                       "Cost per applicant": st.column_config.NumberColumn(format="%.4f")},
    )
    st.caption("Thresholds are searched in steps of 0.01 (FP cost fixed at 1). The more a missed default costs "
               "relative to a declined good applicant, the lower the threshold and the fewer approvals. All costs "
               "are relative units, not financial losses.")


# ==================================================================== layout
PAGES = {
    "📊  Dashboard": "dashboard",
    "👤  Single Applicant": "single",
    "📁  Batch Prediction": "batch",
    "🎯  Risk Policy Simulator": "policy",
    "⚖️  Model Comparison": "comparison",
    "🔍  Explainability": "explain",
}


# Draws the sidebar navigation and opens the page the user selected.
# Prediction pages are opened only after the saved models load successfully.
def main() -> None:
    with st.sidebar:
        st.markdown("## 🛡️ RiskAegis")
        st.caption("Intelligent Credit Risk Assessment")
        st.divider()
        choice = PAGES[st.radio("Navigation", list(PAGES), label_visibility="collapsed")]
        st.divider()
        st.caption("Data: Home Credit Default Risk (application table). Scores support, not replace, "
                   "credit decisions.")

    if choice == "dashboard":
        page_dashboard()
    elif choice == "comparison":
        page_comparison()
    elif choice == "explain":
        page_explainability()
    else:
        predictor = require_predictor(choice)
        if predictor is None:
            return
        if choice == "single":
            page_single(predictor)
        elif choice == "policy":
            page_policy(predictor)
        else:
            page_batch(predictor)


main()
