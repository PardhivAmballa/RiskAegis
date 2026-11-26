"""Model feature importance and SHAP summaries for saved classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.model_selection import train_test_split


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


def _stratified_indices(y: np.ndarray, sample_size: int, random_state: int) -> np.ndarray:
    """Select a reproducible minority-class-aware sample from the held-out set."""
    size = min(sample_size, len(y))
    selected, _ = train_test_split(
        np.arange(len(y)),
        train_size=size,
        random_state=random_state,
        stratify=y,
    )
    return np.sort(selected)


def _positive_class_values(values: Any, rows: int, columns: int) -> np.ndarray:
    """Normalize SHAP's binary-class return formats to (rows, features)."""
    if hasattr(values, "values"):
        values = values.values
    if isinstance(values, list):
        values = values[-1]
    array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[:2] == (rows, columns):
            array = array[:, :, -1]
        elif array.shape[1:] == (rows, columns):
            array = array[-1]
    if array.shape != (rows, columns):
        raise ValueError(f"Unexpected SHAP output shape: {array.shape}")
    return array


def _compute_shap(model: Any, name: str, background: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Use Tree SHAP where supported and Kernel SHAP for AdaBoost."""
    if name.startswith("adaboost"):
        explainer = shap.KernelExplainer(
            lambda values: model.predict_proba(values)[:, 1],
            background,
        )
        values = explainer.shap_values(
            samples,
            nsamples=100,
            l1_reg="num_features(20)",
        )
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(samples)
    return _positive_class_values(values, samples.shape[0], samples.shape[1])


def run_explainability(sample_size: int = 120, random_state: int = 42) -> pd.DataFrame:
    """Save SHAP and native importance summaries for each baseline/PCA model."""
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    y_test = np.load(PROCESSED / "y_test.npy")
    feature_names = json_feature_names()
    if X_test.shape[1] != len(feature_names):
        raise ValueError("Feature metadata does not match the saved test matrix")

    sample_indices = _stratified_indices(y_test, sample_size, random_state)
    X_sample = X_test[sample_indices].toarray()
    X_sample_pca = np.asarray(X_test_pca[sample_indices])
    y_sample = y_test[sample_indices]
    rng = np.random.default_rng(random_state)
    background_size = min(30, len(sample_indices))
    background_indices = rng.choice(len(sample_indices), background_size, replace=False)
    background = {
        "baseline": X_sample[background_indices],
        "pca": X_sample_pca[background_indices],
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    model_names = [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)]
    for model_name in model_names:
        is_pca = model_name.endswith("_pca")
        input_matrix = X_test_pca if is_pca else X_test
        samples = (
            X_sample_pca
            if is_pca
            else X_sample
        )
        model_path = MODELS / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Required model missing: {model_path}")
        model = joblib.load(model_path)
        names = (
            [f"PC_{index + 1:02d}" for index in range(samples.shape[1])]
            if is_pca
            else feature_names
        )

        shap_values = _compute_shap(
            model,
            model_name,
            background["pca" if is_pca else "baseline"],
            samples,
        )
        native_importance = getattr(
            model, "feature_importances_", np.zeros(samples.shape[1])
        )
        if len(native_importance) != samples.shape[1]:
            raise ValueError(f"Feature importance shape mismatch for {model_name}")
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

        for feature, shap_importance, model_importance in zip(
            names, mean_abs_shap, native_importance
        ):
            rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "mean_abs_shap": float(shap_importance),
                    "model_feature_importance": float(model_importance),
                    "sample_rows": len(samples),
                }
            )

        top = np.argsort(mean_abs_shap)[-20:]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(np.asarray(names)[top], mean_abs_shap[top], color="#4169a1")
        ax.set_title(f"{model_name}: mean absolute SHAP (class 1)")
        ax.set_xlabel("Mean |SHAP value|")
        fig.tight_layout()
        fig.savefig(OUTPUT / f"{model_name}_shap_summary.png", dpi=160)
        plt.close(fig)

    result = pd.DataFrame(rows).sort_values(
        ["model", "mean_abs_shap"], ascending=[True, False]
    )
    result.to_csv(OUTPUT / "feature_explanations.csv", index=False)
    return result


def json_feature_names() -> list[str]:
    """Load transformed feature names created by the preprocessing pipeline."""
    metadata_path = PROCESSED / "feature_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Feature metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return list(metadata["feature_names"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=120)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    result = run_explainability(args.sample_size, args.random_state)
    print(f"Saved {len(result)} feature/model rows to {OUTPUT}")


if __name__ == "__main__":
    main()
