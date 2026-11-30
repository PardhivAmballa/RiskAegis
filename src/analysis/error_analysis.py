"""Aggregate false-positive/false-negative and segment error analysis."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allows `python src/analysis/error_analysis.py`
    sys.path.insert(0, str(ROOT))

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


# Splits test applicants into segments: quartiles for numbers (e.g. age), categories for text.
# Rows with no or conflicting category are labelled '__unknown__' / '__ambiguous__', not guessed.
def _segments(X: sparse.csr_matrix, feature_names: list[str]) -> dict[str, pd.Series]:
    """Create reproducible quartile and one-hot category segments from held-out features.

    For categorical segments with one-hot encoded columns the category label is
    determined by the column with the **highest** value among the matching OHE
    columns. All-zero rows are labelled ``"__unknown__"``; non-zero ties are
    labelled ``"__ambiguous__"`` rather than picking the first column via
    argmax, which would silently assign a spurious category label.

    ``CODE_GENDER=XNA`` is a known category in the training data (applicants
    whose gender is not recorded or is explicitly not applicable).  It appears
    as a separate OHE column ``categorical__CODE_GENDER_XNA`` and is treated as
    a valid segment value here.
    """
    segments: dict[str, pd.Series] = {}
    for source_name in NUMERIC_SEGMENTS:
        feature_name = f"numerical__{source_name}"
        if feature_name not in feature_names:
            continue
        values = X[:, feature_names.index(feature_name)].toarray().ravel()
        if values.size == 0:
            continue
        n_bins = min(4, len(values))
        quartiles = pd.qcut(
            pd.Series(values).rank(method="first"),
            q=n_bins,
            labels=[f"Q{index + 1}" for index in range(n_bins)],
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

        # A normal one-hot row has one maximum. Preserve unknown all-zero rows
        # and mark malformed multi-hot ties as ambiguous instead of picking an
        # arbitrary category via argmax.
        row_max = values.max(axis=1)
        tied_maxima = np.isclose(values, row_max[:, None]).sum(axis=1) > 1
        all_zero_mask = row_max == 0
        labels = np.full(len(values), "__unknown__", dtype=object)
        labels[tied_maxima & ~all_zero_mask] = "__ambiguous__"
        unique_maxima = ~tied_maxima & ~all_zero_mask
        selected = np.argmax(values[unique_maxima], axis=1)
        labels[unique_maxima] = np.asarray(categories, dtype=object)[selected]
        segments[source_name] = pd.Series(labels)
    return segments


# Counts errors inside each value of one segment, e.g. missed defaults among Q1 incomes.
# Returns one row per segment value with error rate, false-alarm rate and missed-default rate.
def _segment_rates(y_true: np.ndarray, y_pred: np.ndarray, group: pd.Series) -> list[dict[str, object]]:
    """Summarize errors and missed-default rate for each segment value."""
    rows = []
    for value in sorted(group.dropna().unique()):
        mask = group.to_numpy() == value
        actual = y_true[mask]
        predicted = y_pred[mask]
        if len(actual) == 0:
            continue
        cm = confusion_matrix(actual, predicted, labels=[0, 1])
        if cm.shape != (2, 2):
            continue
        tn, fp, fn, tp = cm.ravel()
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


# Compares every pair of models to see which missed defaults they share and which only one misses.
# Returns a table with shared counts and Jaccard overlap (1.0 means they miss exactly the same).
def _false_negative_overlap(
    false_negatives: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Return pairwise overlap and Jaccard similarity of missed-default sets."""
    rows = []
    names = list(false_negatives)
    for index, model_a in enumerate(names):
        for model_b in names[index + 1:]:
            missed_a = false_negatives[model_a]
            missed_b = false_negatives[model_b]
            intersection = int(np.logical_and(missed_a, missed_b).sum())
            union = int(np.logical_or(missed_a, missed_b).sum())
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "shared_missed_defaults": intersection,
                    "missed_only_by_a": int(np.logical_and(missed_a, ~missed_b).sum()),
                    "missed_only_by_b": int(np.logical_and(missed_b, ~missed_a).sum()),
                    "jaccard_overlap": float(intersection / union) if union else 1.0,
                }
            )
    return pd.DataFrame(rows)


# Runs error analysis for all ten models on the test set: totals, per-segment rates and overlap.
# Writes the error CSVs, plots and metadata to reports/analysis/ after checking pipeline order.
def run_error_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare errors for all baseline/PCA models on the shared held-out split."""
    run_id = completed_run_id(PROCESSED)
    require_models_from_run(run_id, [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)], MODELS)
    thresholds = load_selected_thresholds(REPORTS, run_id)
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    y_test = np.load(PROCESSED / "y_test.npy")
    feature_metadata = json.loads(
        (PROCESSED / "feature_metadata.json").read_text(encoding="utf-8")
    )
    feature_names = feature_metadata["feature_names"]
    if len(y_test) != X_test.shape[0] or len(y_test) != X_test_pca.shape[0]:
        raise ValueError("Held-out targets and matrix row counts differ")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    segments = _segments(X_test, feature_names)
    summary_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    false_negatives: dict[str, np.ndarray] = {}

    for model_name in [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)]:
        is_pca = model_name.endswith("_pca")
        model_path = MODELS / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Required model missing: {model_path}")
        model = joblib.load(model_path)
        matrix = X_test_pca if is_pca else X_test
        if model.n_features_in_ != matrix.shape[1]:
            raise ValueError(
                f"{model_name} expects {model.n_features_in_} features, "
                f"but its test matrix has {matrix.shape[1]}"
            )
        # Same decision rule as reports/model_comparison.csv: score >= selected threshold.
        threshold = thresholds[model_name]
        prediction = apply_threshold(model.predict_proba(matrix)[:, 1], threshold)
        false_negatives[model_name] = (y_test == 1) & (prediction == 0)
        tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
        summary_rows.append(
            {
                "model": model_name,
                "threshold": threshold,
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

        for segment_name, group in segments.items():
            for rates in _segment_rates(y_test, prediction, group):
                segment_rows.append(
                    {"model": model_name, "segment": segment_name, **rates}
                )

    summary = pd.DataFrame(summary_rows)
    segment_results = pd.DataFrame(segment_rows)
    overlap = _false_negative_overlap(false_negatives)
    summary.to_csv(OUTPUT / "error_summary.csv", index=False)
    segment_results.to_csv(OUTPUT / "error_rates_by_segment.csv", index=False)
    overlap.to_csv(OUTPUT / "false_negative_overlap.csv", index=False)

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

    model_names = list(false_negatives)
    overlap_matrix = np.zeros((len(model_names), len(model_names)), dtype=int)
    for row_index, model_a in enumerate(model_names):
        for column_index, model_b in enumerate(model_names):
            overlap_matrix[row_index, column_index] = int(
                np.logical_and(
                    false_negatives[model_a], false_negatives[model_b]
                ).sum()
            )
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(overlap_matrix, cmap="Reds")
    ax.set_xticks(range(len(model_names)), model_names, rotation=45, ha="right")
    ax.set_yticks(range(len(model_names)), model_names)
    ax.set_title("Cross-model overlap of missed defaults (false negatives)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Model")
    fig.colorbar(image, ax=ax, label="Shared missed defaults")
    fig.tight_layout()
    fig.savefig(OUTPUT / "false_negative_overlap.png", dpi=160)
    plt.close(fig)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_run_id": run_id,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "test_rows": int(len(y_test)),
        "transformed_features": int(X_test.shape[1]),
        "pca_components": int(X_test_pca.shape[1]),
        "decision_rule": (
            "class-1 score >= the model's cross-validation-selected threshold "
            "from reports/evaluation_metadata.json"
        ),
        "thresholds": {name: thresholds[name] for name in sorted(thresholds)},
        "unknown_category_label": "__unknown__",
        "tied_category_label": "__ambiguous__",
        "false_negative_overlap_rows": int(len(overlap)),
    }
    (OUTPUT / "error_analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return summary, segment_results


# Command-line entry point: runs the error analysis and prints how many rows were saved.
# Called when the file is run as `python src/analysis/error_analysis.py`.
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
