"""Inference-time feature-replacement (perturbation) ablation for baseline and PCA models.

IMPORTANT METHODOLOGICAL QUALIFICATION:
---------------------------------------
This analysis is strictly an **inference-time feature replacement (mean substitution/
permutation) perturbation experiment** on already-fitted models. It is **NOT**
equivalent to retraining models from scratch without each feature group.

Key distinctions and limitations:
1. Retraining without a feature group allows models (especially gradient boosting)
   to adapt, finding alternate split paths and reallocating tree capacity to correlated
   surrogate features. Inference-time mean replacement tests the fixed model's sensitivity
   to sudden feature neutralization at inference time.
2. In baseline sparse inputs, replacing columns with training means creates synthetic
   fractional values across mutually exclusive one-hot dummy variables (e.g., 85
   employment/organization columns simultaneously taking small non-zero values),
   producing out-of-distribution feature states.
3. In XGBoost, mean imputation alters split traversal compared to native missing/default
   branch routing. Furthermore, because decision thresholds (e.g., 0.64 for XGBoost)
   are held fixed from unperturbed cross-validation, the resulting downward compression
   in predicted probability scores causes positive-class recall to collapse sharply
   (e.g., falling to 0.004 in employment/organization), reflecting threshold rigidity
   under distribution shift rather than purely an absence of predictive ranking power.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allows `python src/analysis/ablation.py`
    sys.path.insert(0, str(ROOT))

from src.cli_status import report_status, run_task  # noqa: E402
from src.preprocessing import completed_run_id  # noqa: E402
from src.thresholds import apply_threshold, load_selected_thresholds  # noqa: E402
from src.train_models import require_models_from_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "analysis"
MODEL_NAMES = (
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
)

# AMT_REQ_CREDIT_BUREAU_* columns and their imputer-generated indicators are
# credit-bureau request counts, not loan or income amounts. The exclusion guard
# in _group_indices() keeps both out of the "financial" group.
_CREDIT_BUREAU_REQUEST_PREFIX = "AMT_REQ_"

FEATURE_GROUPS = {
    "external_credit": ("EXT_SOURCE",),
    # Matches AMT_CREDIT, AMT_ANNUITY, AMT_INCOME_TOTAL, AMT_GOODS_PRICE, etc.
    # Does NOT match AMT_REQ_* (see _CREDIT_BUREAU_REQUEST_PREFIX guard below).
    "financial": ("AMT_",),
    "demographic": (
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "CNT_CHILDREN",
        "CNT_FAM_MEMBERS",
        "CODE_GENDER",
        "NAME_FAMILY_STATUS",
        "NAME_EDUCATION_TYPE",
    ),
    "housing": (
        "APARTMENTS",
        "BASEMENTAREA",
        "YEARS_BUILD",
        "COMMONAREA",
        "ELEVATORS",
        "ENTRANCES",
        "FLOORS",
        "LANDAREA",
        "LIVING",
        "NONLIVING",
        "TOTALAREA",
        "NAME_HOUSING_TYPE",
        "HOUSETYPE",
        "WALLSMATERIAL",
        "EMERGENCYSTATE",
    ),
    "employment_and_organization": ("OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_INCOME_TYPE"),
    "application_process": ("HOUR_APPR_PROCESS", "WEEKDAY_APPR_PROCESS", "FLAG_DOCUMENT"),
}


# Calculates ROC-AUC, PR-AUC, F1, recall and precision for the default class on one matrix.
# Used to score each model before and after a group of features is removed.
# Hard labels use the model's evaluation-selected threshold, kept fixed across ablations.
def _scores(
    model: Any,
    matrix: "sparse.csr_matrix | np.ndarray",
    y_true: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Return positive-class metrics for a held-out matrix."""
    probability = model.predict_proba(matrix)[:, 1]
    prediction = apply_threshold(probability, threshold)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, pos_label=1, zero_division=0)),
        "class_1_recall": float(recall_score(y_true, prediction, pos_label=1, zero_division=0)),
        "class_1_precision": float(
            precision_score(y_true, prediction, pos_label=1, zero_division=0)
        ),
    }


# Sorts the transformed column names into readable feature groups (financial, housing, ...).
# Returns the column positions of each group; AMT_REQ_* bureau counts are kept out of 'financial'.
def _group_indices(feature_names: list[str]) -> dict[str, list[int]]:
    """Map transformed column names to non-overlapping human-readable groups.

    Key correction vs. the original implementation
    -----------------------------------------------
    ``AMT_REQ_CREDIT_BUREAU_*`` features and their missingness indicators are
    credit-bureau enquiry counts, not monetary amounts. Transformed indicator
    names include a ``missingindicator_`` prefix, so match the request prefix
    anywhere in the source name before assigning the broad ``AMT_`` group.
    """
    groups: dict[str, list[int]] = {name: [] for name in FEATURE_GROUPS}
    groups["other"] = []

    for index, feature in enumerate(feature_names):
        # ColumnTransformer prefixes transformed names as "<transformer>__<source>".
        source_name = feature.split("__", 1)[-1]
        matched = False
        for group, patterns in FEATURE_GROUPS.items():
            # Guard: AMT_REQ_* must NOT match the "financial" group.
            if group == "financial" and _CREDIT_BUREAU_REQUEST_PREFIX in source_name:
                continue
            if any(pattern in source_name for pattern in patterns):
                groups[group].append(index)
                matched = True
                break
        if not matched:
            groups["other"].append(index)

    return {name: indices for name, indices in groups.items() if indices}


# Measures how much each model's test performance drops when one feature group is neutralised.
# Baseline: columns set to training means; PCA: components shuffled. Writes the ablation reports.
def run_ablation() -> pd.DataFrame:
    """Evaluate inference-time feature-replacement perturbation on the saved test split; models are not refitted.

    Ablation methodology & qualifications
    -------------------------------------
    **Inference-time feature replacement (not model retraining)**
    This function performs an inference-time perturbation experiment by replacing
    target feature groups in the held-out test matrix while keeping model parameters
    fixed. It is NOT equivalent to retraining models from scratch without those features.
    In true retraining, tree ensembles adapt by discovering surrogate splits on correlated
    features; in contrast, this experiment measures the sensitivity and fragility of
    the fixed model when specific split paths are neutralized.

    *Baseline models (sparse CSR input):*
    Each ablated column is replaced with its **training-set column mean**
    (computed from ``X_train``, never from ``X_test`` — strictly preventing data leakage).
    Setting a column to its training mean removes that column's predictive variance
    across rows. However, for categorical groups (such as ``employment_and_organization``),
    replacing one-hot dummy columns with fractional means forces all mutually exclusive
    categories to take non-zero values simultaneously. For XGBoost, this produces
    out-of-distribution inputs and alters split routing relative to default sparsity paths.
    Combined with fixed decision thresholds (e.g. 0.64 for XGBoost), this causes raw
    scores to compress downward, driving class-1 recall down to very low levels
    (e.g. 0.004 in employment).

    *PCA models (dense input):*
    Each PCA component is a linear projection of *all* original features, so
    "masking a source group" in PCA space is ill-posed. Instead we use
    **permutation ablation**: the values in the target component block are
    shuffled randomly across test rows using a fixed seed, destroying the
    signal in those components without introducing out-of-distribution values.

    Both strategies measure post-training model dependence on input representations,
    not causal attribution or refitted model performance.
    """
    # ----- Check the pipeline order, then load artifacts -----
    run_id = completed_run_id(PROCESSED)
    require_models_from_run(run_id, [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)], MODELS)
    thresholds = load_selected_thresholds(REPORTS, run_id)
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    X_train = sparse.load_npz(PROCESSED / "X_train.npz").tocsr()
    y_test = np.load(PROCESSED / "y_test.npy")
    metadata = json.loads(
        (PROCESSED / "feature_metadata.json").read_text(encoding="utf-8")
    )
    feature_names: list[str] = metadata["feature_names"]

    if X_test.shape != (len(y_test), len(feature_names)):
        raise ValueError("Held-out matrix does not match target and feature metadata")
    if X_test_pca.shape[0] != len(y_test):
        raise ValueError("PCA test matrix does not match held-out targets")

    # Training-set column means — computed from X_train only (no leakage).
    # sparse.csr_matrix.mean(axis=0) returns a (1, n_features) matrix; flatten to 1-D.
    train_col_means: np.ndarray = np.asarray(X_train.mean(axis=0)).ravel()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    groups = _group_indices(feature_names)
    pca_groups = {
        "components_1_10": list(range(0, min(10, X_test_pca.shape[1]))),
        "components_11_25": list(range(10, min(25, X_test_pca.shape[1]))),
        "components_26_50": list(range(25, X_test_pca.shape[1])),
    }
    # Fixed seed: permutation ablation results are fully reproducible.
    rng = np.random.default_rng(42)

    for model_name in MODEL_NAMES:
        for is_pca in (False, True):
            suffix = "_pca" if is_pca else ""
            model_path = MODELS / f"{model_name}{suffix}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Required model missing: {model_path}")

            model = joblib.load(model_path)
            threshold = thresholds[model_name + suffix]
            matrix = X_test_pca if is_pca else X_test
            ablation_groups = pca_groups if is_pca else groups
            group_kind = "pca_component_group" if is_pca else "feature_group"

            # Full-input baseline row (no ablation).
            rows.append(
                {
                    "model": model_name + suffix,
                    "ablation": "full_input",
                    "removed_columns": 0,
                    "threshold": threshold,
                    **_scores(model, matrix, y_test, threshold),
                }
            )

            for group_name, indices in ablation_groups.items():
                if not indices:
                    continue

                if is_pca:
                    # Permutation ablation for PCA models.
                    # Shuffle each target component column independently so that
                    # within-column marginal distribution is preserved but cross-row
                    # signal is destroyed.
                    ablated = np.array(matrix, copy=True)
                    for col_idx in indices:
                        ablated[:, col_idx] = rng.permutation(ablated[:, col_idx])
                else:
                    # Mean-imputation ablation for baseline models.
                    # LIL (list-of-lists) format supports efficient column assignment;
                    # the matrix is converted back to CSR for model prediction.
                    ablated_lil = X_test.tolil()
                    idx_arr = np.array(indices)
                    ablated_lil[:, idx_arr] = train_col_means[idx_arr]
                    ablated = ablated_lil.tocsr()

                rows.append(
                    {
                        "model": model_name + suffix,
                        "ablation": group_name,
                        "ablation_type": group_kind,
                        "removed_columns": len(indices),
                        "threshold": threshold,
                        **_scores(model, ablated, y_test, threshold),
                    }
                )

    # ----- Aggregate and save -----
    results = pd.DataFrame(rows)
    full_scores = results[results["ablation"] == "full_input"].set_index("model")
    results["roc_auc_change_from_full"] = results.apply(
        lambda row: row["roc_auc"] - full_scores.loc[row["model"], "roc_auc"],
        axis=1,
    )
    results.to_csv(OUTPUT / "feature_ablation.csv", index=False)
    run_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_run_id": run_id,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "test_rows": int(len(y_test)),
        "transformed_features": int(X_test.shape[1]),
        "pca_components": int(X_test_pca.shape[1]),
        "decision_rule": (
            "class-1 score >= the model's cross-validation-selected threshold from "
            "reports/evaluation_metadata.json, held fixed across every ablation"
        ),
        "thresholds": {name: thresholds[name] for name in sorted(thresholds)},
        "baseline_ablation": "replace source columns with training-split column means",
        "pca_ablation": "permute component columns across held-out rows",
    }
    (OUTPUT / "ablation_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )

    # ----- Plot -----
    plot_data = results[results["ablation"] != "full_input"]
    pivot = plot_data.pivot(
        index="ablation", columns="model", values="roc_auc_change_from_full"
    )
    ax = pivot.plot(kind="bar", figsize=(14, 6), width=0.85)
    ax.set_ylabel("ROC-AUC change from full input")
    ax.set_title(
        "Held-out feature/component-group ablation\n"
        "(mean-imputation for baseline models; permutation for PCA models)"
    )
    ax.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT / "feature_ablation_roc_auc.png", dpi=160)
    plt.close()

    return results


# Reduces the ablation table to row counts and the largest ROC-AUC drop per model.
# Used for the status dictionary; the full table stays in reports/analysis/feature_ablation.csv.
def summarize_ablation(results: pd.DataFrame) -> dict[str, Any]:
    """Return a compact summary of a :func:`run_ablation` result."""
    ablated = results[results["ablation"] != "full_input"]
    largest_drop: dict[str, dict[str, Any]] = {}
    for model_name, group in ablated.groupby("model"):
        worst = group.loc[group["roc_auc_change_from_full"].idxmin()]
        largest_drop[str(model_name)] = {
            "ablation": str(worst["ablation"]),
            "roc_auc_change_from_full": float(worst["roc_auc_change_from_full"]),
        }
    return {
        "rows": int(len(results)),
        "models": int(results["model"].nunique()),
        "largest_roc_auc_drop_by_model": largest_drop,
        "reports": [
            "reports/analysis/feature_ablation.csv",
            "reports/analysis/ablation_metadata.json",
            "reports/analysis/feature_ablation_roc_auc.png",
        ],
    }


# Runs the ablation study and returns a status dictionary (never raises for ordinary failures).
def run_ablation_with_status() -> dict[str, Any]:
    """Run ablation and return a structured success/failure status."""
    return run_task("ablation", run_ablation, summarize=summarize_ablation)


# Command-line entry point: prints one line on success, the error and traceback on failure.
# Called when the file is run as `python src/analysis/ablation.py`; returns the exit code.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    status = run_ablation_with_status()
    summary = status.get("summary", {})
    return report_status(
        status,
        f"Ablation completed: {summary.get('rows', 0)} rows for {summary.get('models', 0)} "
        "models; reports -> reports/analysis/feature_ablation.csv",
    )


if __name__ == "__main__":
    sys.exit(main())
