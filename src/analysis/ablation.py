"""Held-out feature-group ablation for baseline and PCA models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUT = ROOT / "reports" / "analysis"
MODEL_NAMES = (
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
)

FEATURE_GROUPS = {
    "external_credit": ("EXT_SOURCE",),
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


def _scores(model: Any, matrix: sparse.csr_matrix | np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Return the requested positive-class metrics for a held-out matrix."""
    prediction = model.predict(matrix)
    probability = model.predict_proba(matrix)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, pos_label=1, zero_division=0)),
        "class_1_recall": float(recall_score(y_true, prediction, pos_label=1, zero_division=0)),
        "class_1_precision": float(precision_score(y_true, prediction, pos_label=1, zero_division=0)),
    }


def _group_indices(feature_names: list[str]) -> dict[str, list[int]]:
    """Map transformed columns into non-overlapping human-readable groups."""
    groups = {name: [] for name in FEATURE_GROUPS}
    groups["other"] = []
    for index, feature in enumerate(feature_names):
        source_name = feature.split("__", 1)[-1]
        matched = False
        for group, patterns in FEATURE_GROUPS.items():
            if any(pattern in source_name for pattern in patterns):
                groups[group].append(index)
                matched = True
                break
        if not matched:
            groups["other"].append(index)
    return {name: indices for name, indices in groups.items() if indices}


def run_ablation() -> pd.DataFrame:
    """Evaluate group masking on the saved test split; models are not refitted."""
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    y_test = np.load(PROCESSED / "y_test.npy")
    metadata = json.loads(
        (PROCESSED / "feature_metadata.json").read_text(encoding="utf-8")
    )
    feature_names = metadata["feature_names"]
    if X_test.shape != (len(y_test), len(feature_names)):
        raise ValueError("Held-out matrix does not match target and feature metadata")
    if X_test_pca.shape[0] != len(y_test):
        raise ValueError("PCA test matrix does not match held-out targets")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    groups = _group_indices(feature_names)
    pca_groups = {
        "components_1_10": list(range(0, min(10, X_test_pca.shape[1]))),
        "components_11_25": list(range(10, min(25, X_test_pca.shape[1]))),
        "components_26_50": list(range(25, X_test_pca.shape[1])),
    }

    for model_name in MODEL_NAMES:
        for is_pca in (False, True):
            suffix = "_pca" if is_pca else ""
            model_path = MODELS / f"{model_name}{suffix}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Required model missing: {model_path}")
            model = joblib.load(model_path)
            matrix = X_test_pca if is_pca else X_test
            ablation_groups = pca_groups if is_pca else groups
            group_kind = "pca_component_group" if is_pca else "feature_group"

            rows.append(
                {
                    "model": model_name + suffix,
                    "ablation": "full_input",
                    "removed_columns": 0,
                    **_scores(model, matrix, y_test),
                }
            )
            for group_name, indices in ablation_groups.items():
                if not indices:
                    continue
                if is_pca:
                    ablated = np.array(matrix, copy=True)
                    ablated[:, indices] = 0
                else:
                    mask = np.ones(matrix.shape[1], dtype=np.float64)
                    mask[indices] = 0
                    ablated = matrix.multiply(mask).tocsr()
                rows.append(
                    {
                        "model": model_name + suffix,
                        "ablation": group_name,
                        "ablation_type": group_kind,
                        "removed_columns": len(indices),
                        **_scores(model, ablated, y_test),
                    }
                )

    results = pd.DataFrame(rows)
    full_scores = results[results["ablation"] == "full_input"].set_index("model")
    results["roc_auc_change_from_full"] = results.apply(
        lambda row: row["roc_auc"] - full_scores.loc[row["model"], "roc_auc"],
        axis=1,
    )
    results.to_csv(OUTPUT / "feature_ablation.csv", index=False)
    plot_data = results[results["ablation"] != "full_input"]
    pivot = plot_data.pivot(index="ablation", columns="model", values="roc_auc_change_from_full")
    ax = pivot.plot(kind="bar", figsize=(14, 6), width=0.85)
    ax.set_ylabel("ROC-AUC change from full input")
    ax.set_title("Held-out feature/component-group ablation")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT / "feature_ablation_roc_auc.png", dpi=160)
    plt.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    results = run_ablation()
    print(f"Saved {len(results)} ablation rows to {OUTPUT}")


if __name__ == "__main__":
    main()
