"""Held-out evaluation for saved RiskAegis models.

Inputs: data/processed/X_test.npz, y_test.npy, y_train.npy, X_test_pca.npy,
models/*.joblib and models/oof_scores/*.npy (out-of-fold training scores).
Outputs: reports/model_comparison.{csv,json} and per-model classification,
confusion-matrix, ROC/PR curve, and threshold-sweep artifacts under
reports/evaluation/.

Threshold selection
-------------------
Decision thresholds are chosen from **cross-validated (out-of-fold) scores
on the training rows**, written by train_models.py, never from the test set.
For each model the threshold that maximises out-of-fold F1 for class 1 is
selected and then applied unchanged to the test set. If a model has no
out-of-fold scores (training ran with --cv-folds 0), 0.5 is used instead.
The default 0.5 threshold is also reported for direct comparison.
TARGET=1 metrics are highlighted as payment-difficulty recall/precision.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone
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
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from src.cli_status import report_status, run_task
    from src.preprocessing import completed_run_id
    from src.train_models import require_models_from_run
except ModuleNotFoundError as exc:  # executed as `python src/evaluate.py`
    if exc.name != "src":
        raise
    from cli_status import report_status, run_task  # type: ignore[no-redef]
    from preprocessing import completed_run_id  # type: ignore[no-redef]
    from train_models import require_models_from_run  # type: ignore[no-redef]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
_DEFAULT_THRESHOLD = 0.5


# Tries thresholds 0.00-1.00 on out-of-fold training scores and keeps the best default-class F1.
# Uses training rows only (cross-validated), so the test set stays untouched for a fair evaluation.
def _select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_thresholds: int = 101,
) -> float:
    """Return the threshold that maximises class-1 F1 on held-out-fold scores.

    Searches a uniform grid of ``n_thresholds`` candidate values in [0, 1].
    In the event of a tie (identical F1 at multiple thresholds) the highest
    threshold is chosen to prefer precision over recall.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels for the rows being tuned on (training rows).
    scores:
        Class-1 scores for those rows from models that never saw them
        (out-of-fold cross-validation scores).
    n_thresholds:
        Number of candidate thresholds.

    Returns
    -------
    float
        The best threshold in [0, 1].
    """
    grid = np.linspace(0.0, 1.0, n_thresholds)
    best_f1 = -1.0
    best_threshold = _DEFAULT_THRESHOLD
    for threshold in grid:
        preds = (scores >= threshold).astype(int)
        score = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        if score > best_f1 or (
            score == best_f1 and threshold > best_threshold
        ):
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold


# Turns scores into 0/1 predictions at one threshold and computes accuracy, precision, recall, F1.
# Also returns ROC-AUC and PR-AUC, which do not depend on the threshold.
def _metrics_at_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute classification metrics for a given decision threshold."""
    y_pred = (y_scores >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "pr_auc": float(average_precision_score(y_true, y_scores)),
    }


# Draws the ROC and precision-recall curves of all models on the test set in one image.
# Saves reports/evaluation/roc_pr_curves.png so the models can be compared visually.
def _plot_roc_pr(
    y_test: np.ndarray,
    test_scores_by_model: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """Save combined ROC and PR curve plots for all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for name, scores in test_scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        axes[0].plot(fpr, tpr, lw=1.2, label=f"{name} (AUC={auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_test, scores)
        pr_auc = average_precision_score(y_test, scores)
        axes[1].plot(recall, precision, lw=1.2, label=f"{name} (AP={pr_auc:.3f})")

    axes[0].plot(np.array([0.0, 1.0]), np.array([0.0, 1.0]), "k--", lw=0.8)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC curves (test set)")
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curves (test set)")
    axes[1].legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


# Plots out-of-fold training F1 against every threshold for one model, marking the chosen and 0.5.
# Saves <model>_threshold_sweep.png to show why that threshold was selected.
def _plot_threshold_sweep(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    selected_threshold: float,
    out_dir: Path,
) -> None:
    """Save an out-of-fold (cross-validated training) F1 vs. threshold sweep plot."""
    grid = np.linspace(0.0, 1.0, 101)
    f1s = np.asarray([
        f1_score(y_true, (scores >= t).astype(int), pos_label=1, zero_division=0)
        for t in grid
    ], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, f1s, lw=1.5, label="Cross-validated training F1 (class 1)")
    ax.axvline(selected_threshold, color="red", linestyle="--", lw=1.2,
               label=f"Selected threshold = {selected_threshold:.2f}")
    ax.axvline(_DEFAULT_THRESHOLD, color="grey", linestyle=":", lw=1.0,
               label="Default threshold = 0.50")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1 score (class 1)")
    ax.set_title(f"{name}: out-of-fold threshold sweep")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_threshold_sweep.png", dpi=150)
    plt.close(fig)


# Loads one model's out-of-fold training scores (written by train_models.py), or None if absent.
# Raises if the file does not line up with the current training labels.
def _oof_scores(model_key: str, n_train: int) -> np.ndarray | None:
    """Return models/oof_scores/<model_key>.npy, or None when CV was skipped."""
    path = MODELS_DIR / "oof_scores" / f"{model_key}.npy"
    if not path.exists():
        return None
    scores = np.load(path)
    if scores.shape != (n_train,):
        raise ValueError(
            f"{path} has {scores.shape[0]} scores but the training split has {n_train} rows; "
            "re-run train_models.py"
        )
    return scores


# Evaluates all ten saved models on the held-out test set and writes every evaluation report.
# First checks preprocessing finished and all models match its run; returns metrics per model.
def evaluate_models() -> dict[str, dict[str, object]]:
    """Evaluate every saved model on the exact same held-out test split.

    Baseline models read the transformed X_test; PCA models read
    X_test_pca.npy (N_test x 50). Decision thresholds come from each model's
    out-of-fold training scores; no test-set information is used during
    threshold selection.

    Reports are written only after preprocessing has finished and every model
    is confirmed to come from that same preprocessing run.
    """
    names = [
        "decision_tree",
        "random_forest",
        "adaboost",
        "gradient_boosting",
        "xgboost",
    ]
    run_id = completed_run_id(PROCESSED_DIR)
    require_models_from_run(run_id, [*names, *(f"{name}_pca" for name in names)], MODELS_DIR)

    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    X_test = sparse.load_npz(PROCESSED_DIR / "X_test.npz").tocsr()

    # Training labels pair with each model's out-of-fold training scores for thresholds.
    y_train = np.load(PROCESSED_DIR / "y_train.npy")

    pca_test_path = PROCESSED_DIR / "X_test_pca.npy"
    if not pca_test_path.exists():
        raise FileNotFoundError(
            f"Required PCA test matrix missing: {pca_test_path}. "
            "Run train_models.py after preprocessing."
        )
    X_test_pca = np.load(pca_test_path)

    if X_test.shape[0] != len(y_test) or X_test_pca.shape[0] != len(y_test):
        raise ValueError("Test matrices and targets contain different row counts")

    artifacts = [
        (name, MODELS_DIR / f"{name}.joblib", X_test, _oof_scores(name, len(y_train)))
        for name in names
    ]
    artifacts.extend(
        [
            (
                f"{name}_pca",
                MODELS_DIR / f"{name}_pca.joblib",
                X_test_pca,
                _oof_scores(f"{name}_pca", len(y_train)),
            )
            for name in names
        ]
    )

    results: dict[str, dict[str, object]] = {}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reports_dir = REPORTS_DIR / "evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)

    test_scores_by_model: dict[str, np.ndarray] = {}

    # Load and check every model first, so a missing or mismatched model stops the
    # run before any report file is overwritten (no half-old/half-new reports).
    loaded_models: dict[str, Any] = {}
    for name, artifact, test_matrix, _ in artifacts:
        if not artifact.exists():
            raise FileNotFoundError(f"Saved model missing: {artifact}")
        model = joblib.load(artifact)
        if model.n_features_in_ != test_matrix.shape[1]:
            raise ValueError(
                f"{name} expects {model.n_features_in_} features, "
                f"but its test matrix has {test_matrix.shape[1]}"
            )
        loaded_models[name] = model

    for name, artifact, test_matrix, oof_scores in artifacts:
        model = loaded_models[name]

        y_score = (
            model.predict_proba(test_matrix)[:, 1]
            if hasattr(model, "predict_proba")
            else model.predict(test_matrix).astype(float)
        )
        test_scores_by_model[name] = y_score

        # --- Threshold selection on out-of-fold training scores (never test rows) ---
        if oof_scores is not None:
            selected_threshold = _select_threshold(y_train, oof_scores)
            threshold_source = "train_cv_oof_f1_maximisation"
            _plot_threshold_sweep(name, y_train, oof_scores, selected_threshold, reports_dir)
        else:
            selected_threshold = _DEFAULT_THRESHOLD
            threshold_source = "default_0.5_no_cv_scores"

        # --- Test-set metrics at both thresholds ---
        metrics_default = _metrics_at_threshold(y_test, y_score, _DEFAULT_THRESHOLD)
        metrics_selected = _metrics_at_threshold(y_test, y_score, selected_threshold)

        y_pred = (y_score >= selected_threshold).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["0 - no difficulty", "1 - payment difficulty"],
            output_dict=True,
            zero_division=0,
        )

        metrics: dict[str, Any] = {
            # Threshold-selected metrics (primary)
            **{f"selected_{k}": v for k, v in metrics_selected.items()},
            # Default-threshold metrics (reference)
            **{f"default_{k}": v for k, v in metrics_default.items()},
            "threshold_source": threshold_source,
            # Rank-based metrics (threshold-independent)
            "roc_auc": float(roc_auc_score(y_test, y_score)),
            "pr_auc": float(average_precision_score(y_test, y_score)),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
        results[name] = metrics

        pd.DataFrame(report).transpose().to_csv(
            reports_dir / f"{name}_classification_report.csv"
        )
        np.save(reports_dir / f"{name}_confusion_matrix.npy", cm)

        # Confusion-matrix heatmap
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["No difficulty", "Difficulty"])
        ax.set_yticks([0, 1], ["No difficulty", "Difficulty"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        thr_label = f"threshold={selected_threshold:.2f}"
        ax.set_title(f"{name}\n({thr_label})")
        for row in range(2):
            for col in range(2):
                ax.text(col, row, cm[row, col], ha="center", va="center")
        fig.tight_layout()
        fig.savefig(reports_dir / f"{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

    # Combined ROC / PR curves
    _plot_roc_pr(y_test, test_scores_by_model, reports_dir)

    with (REPORTS_DIR / "model_comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    comparison_rows: list[dict[str, Any]] = []
    for model_name, m in results.items():
        comparison_rows.append(
            {
                "model": model_name,
                **{
                    key: value
                    for key, value in m.items()
                    if key not in {"classification_report", "confusion_matrix"}
                },
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        REPORTS_DIR / "model_comparison.csv", index=False
    )
    evaluation_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        # Verified above: the processed data and every model come from this run.
        "pipeline_run_id": run_id,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "train_rows": int(np.load(PROCESSED_DIR / "y_train.npy").shape[0]),
        "test_rows": int(len(y_test)),
        "transformed_features": int(X_test.shape[1]),
        "pca_components": int(X_test_pca.shape[1]),
        "threshold_selection": (
            "class-1 F1 maximisation on out-of-fold (cross-validated) training scores; "
            "default 0.5 only when a model has no out-of-fold scores"
        ),
        "models": {
            name: {
                "threshold_source": metrics["threshold_source"],
                "selected_threshold": metrics["selected_threshold"],
            }
            for name, metrics in results.items()
        },
    }
    (REPORTS_DIR / "evaluation_metadata.json").write_text(
        json.dumps(evaluation_metadata, indent=2), encoding="utf-8"
    )
    return results


# Reduces the full per-model results to the headline numbers and the best model by ROC-AUC.
# Used for the status dictionary; the full detail stays in reports/model_comparison.json.
def summarize_evaluation(results: dict[str, dict[str, object]]) -> dict[str, Any]:
    """Return a compact summary of an :func:`evaluate_models` result."""
    headline = {
        name: {
            key: metrics.get(key)
            for key in ("roc_auc", "pr_auc", "selected_threshold", "selected_f1", "selected_recall")
        }
        for name, metrics in results.items()
    }
    best = max(headline, key=lambda name: float(headline[name]["roc_auc"] or 0.0)) if headline else None
    return {
        "models_evaluated": len(results),
        "best_model_by_roc_auc": best,
        "best_roc_auc": headline[best]["roc_auc"] if best else None,
        "models": headline,
        "reports": [
            "reports/model_comparison.json",
            "reports/model_comparison.csv",
            "reports/evaluation_metadata.json",
            "reports/evaluation/",
        ],
    }


# Runs evaluation and returns a status dictionary (never raises for ordinary failures).
def run_evaluation() -> dict[str, Any]:
    """Evaluate all saved models and return a structured success/failure status."""
    return run_task("evaluate", evaluate_models, summarize=summarize_evaluation)


# Command-line entry point: prints one line on success, the error and traceback on failure.
# Returns the process exit code (0 success, 1 failure).
def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Evaluate saved RiskAegis models").parse_args(argv)
    status = run_evaluation()
    summary = status.get("summary", {})
    best_auc = summary.get("best_roc_auc")
    return report_status(
        status,
        f"Evaluation completed: {summary.get('models_evaluated', 0)} models evaluated; "
        f"best ROC-AUC {summary.get('best_model_by_roc_auc')} "
        f"({best_auc:.4f}); reports -> reports/model_comparison.csv"
        if best_auc is not None
        else "Evaluation completed.",
    )


if __name__ == "__main__":
    sys.exit(main())
