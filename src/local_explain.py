"""Per-applicant (local) SHAP explanations for the saved tree models.

Follows src/analysis/explainability.py: Tree SHAP for Decision Tree, Random
Forest, Gradient Boosting and XGBoost, normalised with its _positive_class_values.
AdaBoost (no Tree SHAP support; its model-level results use Permutation SHAP)
and PCA models (components are not applicant fields) are reported as unavailable.

Reliability guard: an explanation is returned only if base value + sum of SHAP
values reproduces the model's actual output for this applicant, either the
class-1 score (probability scale) or its log-odds (margin scale). Otherwise
ExplanationUnavailable is raised; nothing is approximated or invented.

Contributions of one-hot levels, missing-value indicators and the derived
employment-placeholder flag are summed back to their raw application column
(SHAP values are additive, so the grouping preserves the total).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from src.predict import ID_COLUMN, PLACEHOLDER_INDICATOR, RiskPredictor, _positive_column
except ModuleNotFoundError as exc:  # executed with src/ on sys.path
    if exc.name != "src":
        raise
    from predict import ID_COLUMN, PLACEHOLDER_INDICATOR, RiskPredictor, _positive_column  # type: ignore[no-redef]

TREE_SHAP_MODELS = ("decision_tree", "random_forest", "gradient_boosting", "xgboost")
ADDITIVITY_TOLERANCE = 1e-3

# Wording follows HomeCredit_columns_description.csv; that file is used instead when present.
FEATURE_DESCRIPTIONS = {
    "EXT_SOURCE_1": "Normalised score from external data source 1",
    "EXT_SOURCE_2": "Normalised score from external data source 2",
    "EXT_SOURCE_3": "Normalised score from external data source 3",
    "AMT_INCOME_TOTAL": "Income of the client",
    "AMT_CREDIT": "Credit amount of the loan",
    "AMT_ANNUITY": "Loan annuity",
    "AMT_GOODS_PRICE": "Price of the goods for which the consumer loan is given",
    "DAYS_BIRTH": "Client's age in days at the time of application (negative = days before application)",
    "DAYS_EMPLOYED": "Days before the application the person started current employment "
                     "(includes the 'no employment record' placeholder flag)",
    "DAYS_REGISTRATION": "Days before the application the client changed their registration",
    "DAYS_ID_PUBLISH": "Days before the application the client changed the identity document",
    "DAYS_LAST_PHONE_CHANGE": "Days before the application the client changed phone",
    "CODE_GENDER": "Gender of the client",
    "CNT_CHILDREN": "Number of children the client has",
    "CNT_FAM_MEMBERS": "Number of family members",
    "NAME_CONTRACT_TYPE": "Whether the loan is cash or revolving",
    "NAME_INCOME_TYPE": "Client's income type (businessman, working, maternity leave, ...)",
    "NAME_EDUCATION_TYPE": "Level of highest education the client achieved",
    "NAME_FAMILY_STATUS": "Family status of the client",
    "NAME_HOUSING_TYPE": "Housing situation of the client (renting, living with parents, ...)",
    "OCCUPATION_TYPE": "Kind of occupation the client has",
    "ORGANIZATION_TYPE": "Type of organisation where the client works",
    "FLAG_OWN_CAR": "Whether the client owns a car",
    "FLAG_OWN_REALTY": "Whether the client owns a house or flat",
    "OWN_CAR_AGE": "Age of the client's car",
    "REGION_RATING_CLIENT": "Home Credit's rating of the region where the client lives (1, 2, 3)",
    "REGION_RATING_CLIENT_W_CITY": "Home Credit's rating of the region, taking the city into account (1, 2, 3)",
    "REGION_POPULATION_RELATIVE": "Normalised population of the region where the client lives",
    "FLAG_DOCUMENT_3": "Whether the client provided document 3",
}


class ExplanationUnavailable(RuntimeError):
    """A reliable local explanation cannot be produced for this model/applicant."""


@dataclass
class LocalExplanation:
    model_key: str
    scale: str  # "probability" or "log-odds"
    base_value: float
    output_value: float
    score: float
    contributions: pd.DataFrame  # feature, applicant_value, contribution, direction, description


# Says why a model cannot get a reliable per-applicant explanation (PCA or AdaBoost models).
# Returns None for the four tree models, where exact Tree SHAP is available.
def unavailable_reason(model_key: str) -> str | None:
    """Why a model cannot be explained locally, or None if Tree SHAP applies."""
    if model_key.endswith("_pca"):
        return ("This is a PCA model: its inputs are 50 principal components, each a weighted mix of many "
                "applicant fields, so contributions cannot be attributed to individual applicant features. "
                "Choose a baseline model for a feature-level explanation.")
    if model_key not in TREE_SHAP_MODELS:
        return ("AdaBoost has no exact Tree SHAP, so no per-applicant explanation is shown here (its "
                "model-level Permutation SHAP results are on the Explainability page). "
                "Choose Decision Tree, Random Forest, Gradient Boosting or XGBoost for an exact Tree SHAP explanation.")
    return None


# Loads plain-English meanings of the application columns for the explanation table.
# Uses HomeCredit_columns_description.csv if present, otherwise a built-in list of key columns.
def load_descriptions(raw_dir: Path) -> dict[str, str]:
    """Column descriptions from HomeCredit_columns_description.csv if present, else the built-in subset."""
    descriptions = dict(FEATURE_DESCRIPTIONS)
    path = raw_dir / "HomeCredit_columns_description.csv"
    if path.exists():
        try:
            table = pd.read_csv(path, encoding="latin1")
            rows = table[table["Table"].astype(str).str.contains("application_", case=False, na=False)]
            descriptions.update({str(r["Row"]): str(r["Description"]) for _, r in rows.iterrows()})
        except Exception:  # keep built-in wording if the file has an unexpected layout
            pass
    return descriptions


# Maps a transformed column name (e.g. one-hot 'CODE_GENDER_F') back to its original column.
# Lets contributions be added up per application field instead of per encoded column.
def raw_feature_of(transformed: str, categorical_features: list[str]) -> str:
    """Map a ColumnTransformer output name to the raw application column it came from."""
    if transformed.startswith("numerical__missingindicator_"):
        name = transformed[len("numerical__missingindicator_"):]
    elif transformed.startswith("numerical__"):
        name = transformed[len("numerical__"):]
    elif transformed.startswith("categorical__"):
        rest = transformed[len("categorical__"):]
        matches = [c for c in categorical_features if rest.startswith(f"{c}_")]
        name = max(matches, key=len) if matches else rest
    else:
        name = transformed
    return "DAYS_EMPLOYED" if name == PLACEHOLDER_INDICATOR else name


# Creates a SHAP TreeExplainer for one saved tree model.
# True for XGBoost models, whose predictions depend on sparse (missing) vs dense (zero) input.
def _is_xgboost(model: Any) -> bool:
    return type(model).__module__.split(".")[0] == "xgboost"


# Raises ExplanationUnavailable for unsupported models or if the shap package is missing.
def build_tree_explainer(predictor: RiskPredictor, model_key: str) -> Any:
    reason = unavailable_reason(model_key)
    if reason:
        raise ExplanationUnavailable(reason)
    try:
        import shap
    except ImportError as exc:
        raise ExplanationUnavailable("The `shap` package is not installed (see requirements.txt).") from exc
    return shap.TreeExplainer(predictor.load_model(model_key))


# Explains one applicant's score with exact Tree SHAP, grouped back to application fields.
# Only returns a result if the SHAP values add up to the model's real output; otherwise raises.
def explain_applicant(
    predictor: RiskPredictor,
    model_key: str,
    applicant: pd.DataFrame,
    explainer: Any | None = None,
    descriptions: dict[str, str] | None = None,
) -> LocalExplanation:
    """Exact Tree SHAP explanation for a single applicant row (raw columns)."""
    reason = unavailable_reason(model_key)
    if reason:
        raise ExplanationUnavailable(reason)
    if len(applicant) != 1:
        raise ValueError("explain_applicant expects exactly one applicant row")
    try:
        from src.analysis.explainability import _positive_class_values
    except ImportError as exc:
        raise ExplanationUnavailable(f"Explainability dependencies unavailable: {exc}") from exc

    features, report = predictor.validate(applicant)
    if report.row_errors:
        raise ExplanationUnavailable("; ".join(report.row_errors[0]))
    # The predictor scores this sparse CSR matrix, so the explained score must come from it too.
    matrix = predictor.transform(features)
    model = predictor.load_model(model_key)
    explainer = explainer or build_tree_explainer(predictor, model_key)

    # XGBoost treats entries absent from a sparse matrix as *missing* but a dense 0.0 as a real
    # zero, so densifying changes its prediction. It was trained and is scored on sparse input,
    # so it is explained on that same sparse matrix. scikit-learn trees treat both alike, and
    # their SHAP path needs a dense array.
    shap_input = matrix if _is_xgboost(model) else matrix.toarray()
    values = _positive_class_values(explainer.shap_values(shap_input), 1, matrix.shape[1])[0]
    base = float(np.ravel(explainer.expected_value)[-1])
    total = base + float(values.sum())
    score = float(model.predict_proba(matrix)[0, _positive_column(model)])
    clipped = min(max(score, 1e-12), 1 - 1e-12)
    log_odds = float(np.log(clipped / (1 - clipped)))
    if abs(total - score) <= ADDITIVITY_TOLERANCE:
        scale, output = "probability", score
    elif abs(total - log_odds) <= ADDITIVITY_TOLERANCE * max(1.0, abs(log_odds)):
        scale, output = "log-odds", log_odds
    else:
        raise ExplanationUnavailable(
            "The SHAP values did not reproduce this model's output for the applicant "
            f"(base + contributions = {total:.4f}; score {score:.4f}, log-odds {log_odds:.4f}), "
            "so no explanation is shown."
        )

    names = predictor.preprocessor.get_feature_names_out()
    grouped = (
        pd.DataFrame({"feature": [raw_feature_of(str(n), predictor.categorical_features) for n in names],
                      "contribution": values})
        .groupby("feature", as_index=False)["contribution"].sum()
    )
    row = applicant.rename(columns=lambda c: str(c).strip()).iloc[0]

    # Returns the applicant's own value for a column, or 'not provided (imputed)' if it was blank.
    # Shown next to each contribution so users can see which values the pipeline filled in.
    def shown_value(column: str) -> str:
        value = row.get(column, np.nan)
        return "not provided (imputed)" if pd.isna(value) else str(value)

    descriptions = descriptions if descriptions is not None else FEATURE_DESCRIPTIONS
    grouped["applicant_value"] = grouped["feature"].map(shown_value)
    grouped["direction"] = np.where(grouped["contribution"] >= 0, "raises risk", "lowers risk")
    grouped["description"] = grouped["feature"].map(lambda f: descriptions.get(f, ""))
    grouped = grouped[grouped["feature"] != ID_COLUMN]
    grouped = grouped.reindex(grouped["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return LocalExplanation(model_key, scale, base, output, score,
                            grouped[["feature", "applicant_value", "contribution", "direction", "description"]])
