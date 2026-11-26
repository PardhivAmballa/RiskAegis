"""False-positive/false-negative and segment error analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import confusion_matrix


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
NUMERIC_SEGMENTS = (
    "DAYS_BIRTH",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "EXT_SOURCE_2",
)
CATEGORICAL_SEGMENTS = (
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE",
)


def _segments(X: sparse.csr_matrix, feature_names: list[str]) -> dict[str, pd.Series]:
    """Create reproducible quartile and one-hot category segments from held-out features."""
    segments: dict[str, pd.Series] = {}
    for source_name in NUMERIC_SEGMENTS:
        feature_name = f"numerical__{source_name}"
        if feature_name not in feature_names:
            continue
        values = X[:, feature_names.index(feature_name)].toarray().ravel()
        quartiles = pd.qcut(
            pd.Series(values).rank(method="first"),
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
        )
        segments[source_name] = quartiles.astype(str)

    for source_name in CATEGORICAL_SEGMENTS:
        prefix = f"categorical__{source_name}_"
        indices = [
            i for i, name in enumerate(feature_names) if name.startswith(prefix)
        ]
        if not indices:
            continue
        values = X[:, indices].toarray()
        categories = [feature_names[i][len(prefix):] for i in indices]
        selected = np.argmax(values, axis=1)
        segments[source_name] = pd.Series(
            [categories[index] for index in selected]
        )
    return segments


def _segment_rates(y_true: np.ndarray, y_pred: np.ndarray, group: pd.Series) -> list[dict[str, object]]:
    """Summarize errors and missed-default rate for each segment value."""
    rows = []
    for value in sorted(group.dropna().unique()):
        mask = group.to_numpy() == value
        actual = y_true[mask]
        predicted = y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        rows.append(
            {
                "segment_value": str(value),
                "rows": int(mask.sum()),
                "error_rate": float((fp + fn) / max(mask.sum(), 1)),
                "false_positive_rate": float(fp / max(fp + tn, 1)),
                "false_negative_rate": float(fn / max(fn + tp, 1)),
                "class_1_recall": float(tp / max(fn + tp, 1)),
                "false_positives": int(fp),
                "missed_defaults": int(fn),
            }
        )
    return rows


def run_error_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare errors for all baseline/PCA models on the shared held-out split."""
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    y_test = np.load(PROCESSED / "y_test.npy")
    applicant_ids = np.load(PROCESSED / "applicant_ids_test.npy")
    feature_metadata = json.loads(
        (PROCESSED / "feature_metadata.json").read_text(encoding="utf-8")
    )
    feature_names = feature_metadata["feature_names"]
    if not (len(y_test) == len(applicant_ids) == X_test.shape[0]):
        raise ValueError("Held-out targets, IDs, and matrix row counts differ")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    segments = _segments(X_test, feature_names)
    summary_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    error_frames: list[pd.DataFrame] = []

    for model_name in [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)]:
        is_pca = model_name.endswith("_pca")
        model_path = MODELS / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Required model missing: {model_path}")
        model = joblib.load(model_path)
        matrix = X_test_pca if is_pca else X_test
        prediction = model.predict(matrix)
        probability = model.predict_proba(matrix)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
        summary_rows.append(
            {
                "model": model_name,
                "rows": len(y_test),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives_missed_defaults": int(fn),
                "true_positives": int(tp),
                "class_1_recall": float(tp / max(tp + fn, 1)),
                "false_positive_rate": float(fp / max(fp + tn, 1)),
                "overall_error_rate": float((fp + fn) / len(y_test)),
            }
        )

        errors = prediction != y_test
        error_frames.append(
            pd.DataFrame(
                {
                    "applicant_id": applicant_ids[errors],
                    "model": model_name,
                    "target": y_test[errors],
                    "prediction": prediction[errors],
                    "predicted_probability_class_1": probability[errors],
                    "error_type": np.where(
                        (y_test[errors] == 1) & (prediction[errors] == 0),
                        "false_negative_missed_default",
                        "false_positive",
                    ),
                }
            )
        )

        for segment_name, group in segments.items():
            for rates in _segment_rates(y_test, prediction, group):
                segment_rows.append(
                    {"model": model_name, "segment": segment_name, **rates}
                )

    summary = pd.DataFrame(summary_rows)
    segment_results = pd.DataFrame(segment_rows)
    summary.to_csv(OUTPUT / "error_summary.csv", index=False)
    segment_results.to_csv(OUTPUT / "error_rates_by_segment.csv", index=False)
    pd.concat(error_frames, ignore_index=True).to_csv(
        OUTPUT / "misclassified_applicants.csv", index=False
    )

    ax = summary.set_index("model")[
        ["false_positives", "false_negatives_missed_defaults"]
    ].plot(kind="bar", figsize=(12, 6), color=["#d98c3f", "#a83232"])
    ax.set_ylabel("Applicant count")
    ax.set_title("False positives vs. missed defaults by model")
    ax.set_xlabel("")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT / "error_counts_by_model.png", dpi=160)
    plt.close()
    return summary, segment_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    summary, segments = run_error_analysis()
    print(
        f"Saved error summaries for {len(summary)} models and "
        f"{len(segments)} model-segment groups to {OUTPUT}"
    )


if __name__ == "__main__":
    main()
