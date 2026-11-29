"""Model feature importance and SHAP summaries for saved classifiers."""

from __future__ import annotations

import argparse
import json
import logging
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
import shap
import sklearn
from scipy import sparse
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allows `python src/analysis/explainability.py`
    sys.path.insert(0, str(ROOT))

from src.cli_status import configure_logging, report_status, run_task  # noqa: E402
from src.preprocessing import completed_run_id  # noqa: E402
from src.train_models import require_models_from_run  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUT = ROOT / "reports" / "analysis"
LOGGER = logging.getLogger("riskaegis.explainability")
MODEL_NAMES = (
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
)


# Picks a reproducible sample of rows that keeps the same default / non-default mix as the split.
# Returns sorted row positions; used for the explained rows and for the SHAP background.
def _stratified_indices(y: np.ndarray, sample_size: int, random_state: int) -> np.ndarray:
    """Select a reproducible, stratified subset of a split."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if len(y) == 0:
        raise ValueError("Cannot sample an empty target")
    size = min(sample_size, len(y))
    if size == len(y):
        return np.arange(len(y))
    if size < len(np.unique(y)):
        raise ValueError("sample_size must be at least the number of target classes")
    selected, _ = train_test_split(
        np.arange(len(y)),
        train_size=size,
        random_state=random_state,
        stratify=y,
    )
    return np.sort(selected)


# Tells which scale a model's SHAP values are on: log-odds for boosting, probability for the rest.
# Shown in the UI so SHAP sizes are not wrongly compared across different model types.
def _explanation_scale(model_name: str) -> str:
    """Describe the additive output scale used by the selected explainer."""
    base_name = model_name.removesuffix("_pca")
    return (
        "raw margin (log-odds)"
        if base_name in {"gradient_boosting", "xgboost"}
        else "class-1 probability"
    )


# Converts the different shapes SHAP can return into one (rows x features) array for class 1.
# Needed because SHAP's output format depends on the model type and the library version.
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


# Names the SHAP method used for a model, as recorded in the metadata and shown in the UI.
def _explainer_name(model_name: str) -> str:
    """'Permutation SHAP' for AdaBoost models, 'Tree SHAP (interventional)' otherwise."""
    return "Permutation SHAP" if model_name.startswith("adaboost") else "Tree SHAP (interventional)"


# Largest allowed |base value + sum(SHAP) - model output| for Permutation SHAP rows.
ADDITIVITY_TOLERANCE = 1e-6
# Largest allowed |base value + sum(SHAP) - log-odds of the sparse-input score| for baseline XGBoost
# (XGBoost computes in float32, so exact agreement is only to about 1e-6).
XGBOOST_ADDITIVITY_TOLERANCE = 1e-4


# True for the model whose predictions depend on sparse-vs-dense input: baseline XGBoost.
# XGBoost reads entries absent from a sparse matrix as *missing* but a dense 0.0 as a real zero.
# scikit-learn trees read both as 0.0; PCA models already receive dense component scores.
def _uses_sparse_semantics(model_name: str) -> bool:
    return model_name == "xgboost"


# Densifies a sparse matrix while keeping XGBoost's sparse meaning: absent entries become NaN
# (XGBoost's missing value), stored entries keep their value, including any explicit zeros.
def _sparse_semantics_dense(matrix: sparse.spmatrix) -> np.ndarray:
    """Dense array on which XGBoost predicts exactly as on ``matrix`` itself.

    XGBoost's default ``missing`` is NaN, and an entry absent from a CSR matrix
    is treated as missing. Filling absent entries with NaN (never with 0.0)
    therefore preserves the evaluated model's input semantics while giving SHAP
    and scikit-learn's PDP/ICE the dense array they need.
    """
    coo = sparse.coo_matrix(matrix)
    dense = np.full(coo.shape, np.nan, dtype=float)
    dense[coo.row, coo.col] = coo.data
    return dense


# Builds the explained-row / background array for one baseline model from the sparse matrix.
def _baseline_input(model_name: str, matrix: sparse.spmatrix) -> np.ndarray:
    """NaN-for-absent dense input for baseline XGBoost; zero-dense for the scikit-learn models."""
    if _uses_sparse_semantics(model_name):
        return _sparse_semantics_dense(matrix)
    return sparse.csr_matrix(matrix).toarray()


# Computes SHAP values: exact Tree SHAP for tree models, Permutation SHAP for AdaBoost.
# Uses a background sample from the training split; returns class-1 values per row and feature.
def _compute_shap(
    model: Any,
    name: str,
    background: np.ndarray,
    samples: np.ndarray,
    diagnostics: dict[str, Any] | None = None,
    random_state: int = 42,
    evaluated_input: sparse.spmatrix | None = None,
) -> np.ndarray:
    """Use Tree SHAP where supported and Permutation SHAP for AdaBoost.

    For baseline XGBoost, ``samples`` and ``background`` must use sparse
    semantics (see _sparse_semantics_dense), and ``evaluated_input`` is the
    sparse matrix of the same rows that evaluation scores. Base value + sum of
    SHAP values must then reproduce the log-odds of that sparse-input score;
    otherwise this raises (the largest gap is saved as max_additivity_gap).

    SHAP's TreeExplainer does not support scikit-learn's AdaBoost, so AdaBoost
    is explained model-agnostically on the class-1 probability. Permutation
    SHAP is used rather than Kernel SHAP: Kernel SHAP's per-row weighted
    regression (with LARS feature selection) became singular on this project's
    collinear one-hot columns and produced mean |SHAP| values around 1e10.
    Permutation SHAP has no regression step, so it cannot become singular, and
    each row satisfies base value + sum(SHAP) = model output exactly. That
    identity is checked here; a row that breaks it raises instead of being
    saved. The largest gap is recorded in ``diagnostics["max_additivity_gap"]``.
    """
    if name.startswith("adaboost"):

        def predict_class_1(values: np.ndarray) -> np.ndarray:
            return model.predict_proba(values)[:, 1]

        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.PermutationExplainer(predict_class_1, masker, seed=random_state)
        # 2 * features + 1 evaluations = one antithetic (forward + reverse) permutation per row.
        explanation = explainer(samples, max_evals=2 * samples.shape[1] + 1, silent=True)
        values = np.asarray(explanation.values)
        gap = float(
            np.max(np.abs(np.asarray(explanation.base_values) + values.sum(axis=1) - predict_class_1(samples)))
        )
        if gap > ADDITIVITY_TOLERANCE:
            raise RuntimeError(
                f"{name}: Permutation SHAP values do not add up to the model output "
                f"(max gap {gap:.3g} > {ADDITIVITY_TOLERANCE:g})"
            )
        if diagnostics is not None:
            diagnostics["max_additivity_gap"] = gap
    else:
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional",
        )
        values = explainer.shap_values(samples)
        if _uses_sparse_semantics(name):
            positive = _positive_class_values(values, samples.shape[0], samples.shape[1])
            reference = evaluated_input if evaluated_input is not None else samples
            score = np.clip(model.predict_proba(reference)[:, 1], 1e-12, 1 - 1e-12)
            total = float(np.ravel(explainer.expected_value)[-1]) + positive.sum(axis=1)
            gap = float(np.max(np.abs(total - np.log(score / (1 - score)))))
            if gap > XGBOOST_ADDITIVITY_TOLERANCE:
                raise RuntimeError(
                    f"{name}: Tree SHAP values do not reproduce the sparse-input model output "
                    f"(max log-odds gap {gap:.3g} > {XGBOOST_ADDITIVITY_TOLERANCE:g}); "
                    "the explained rows probably lost XGBoost's missing-value semantics"
                )
            if diagnostics is not None:
                diagnostics["max_additivity_gap"] = gap
            return positive
    return _positive_class_values(values, samples.shape[0], samples.shape[1])


# Draws partial dependence (average) and ICE (per applicant) curves for two key features.
# Shows how changing a feature moves the default score; saves the plot and returns its file name.
def _save_pdp_ice(
    model: Any,
    model_name: str,
    samples: np.ndarray,
    feature_names: list[str],
    random_state: int,
) -> str:
    """Save probability-scale PDP and ICE curves for two representative features.

    ``samples`` must already be in the model's input form: for baseline XGBoost
    that is the NaN-for-absent array from _sparse_semantics_dense, on which
    predict_proba gives exactly the sparse-input scores. PDP/ICE only replaces
    the plotted feature's column with grid values, so every other absent entry
    stays missing, as it is during evaluation.
    """
    if model_name.endswith("_pca"):
        feature_indices = list(range(min(2, samples.shape[1])))
    else:
        feature_indices = [
            feature_names.index(name)
            for name in ("numerical__EXT_SOURCE_2", "numerical__EXT_SOURCE_3")
            if name in feature_names
        ][:2]
    if not feature_indices:
        raise ValueError(f"No suitable PDP/ICE features found for {model_name}")

    display = PartialDependenceDisplay.from_estimator(
        model,
        samples,
        features=feature_indices,
        kind="both",
        response_method="predict_proba",
        target=1,
        subsample=min(60, len(samples)),
        random_state=random_state,
        grid_resolution=20,
        n_jobs=1,
    )
    display.figure_.suptitle(
        f"{model_name}: probability response (PDP and ICE)", y=1.02
    )
    display.figure_.tight_layout()
    filename = f"{model_name}_pdp_ice.png"
    display.figure_.savefig(OUTPUT / filename, dpi=160, bbox_inches="tight")
    plt.close(display.figure_)
    return filename


# Explains all ten models: mean |SHAP| and built-in importance per feature, plus SHAP/PDP plots.
# Writes feature_explanations.csv and metadata after checking the pipeline order.
def run_explainability(
    sample_size: int = 200,
    background_size: int = 50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Save SHAP, native importance, and PDP/ICE outputs for baseline/PCA models.

    SHAP is summarized on a stratified held-out sample. The explainer
    background is sampled independently from the training split, never from
    the rows being explained. PDP/ICE curves show class-1 probability changes.
    """
    # Check every model before the loop writes per-model plots.
    run_id = completed_run_id(PROCESSED)
    require_models_from_run(run_id, [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)], MODELS)
    X_train = sparse.load_npz(PROCESSED / "X_train.npz").tocsr()
    X_test = sparse.load_npz(PROCESSED / "X_test.npz").tocsr()
    X_train_pca = np.load(PROCESSED / "X_train_pca.npy", mmap_mode="r")
    X_test_pca = np.load(PROCESSED / "X_test_pca.npy", mmap_mode="r")
    y_train = np.load(PROCESSED / "y_train.npy")
    y_test = np.load(PROCESSED / "y_test.npy")
    feature_names = json_feature_names()
    if X_train.shape[1] != len(feature_names) or X_test.shape[1] != len(feature_names):
        raise ValueError("Feature metadata does not match the saved matrices")
    if len(y_train) != X_train.shape[0] or len(y_test) != X_test.shape[0]:
        raise ValueError("Targets and feature matrices contain different row counts")

    sample_indices = _stratified_indices(y_test, sample_size, random_state)
    # Baseline rows stay sparse here; each model gets them in its own input form below.
    X_sample_sparse = X_test[sample_indices]
    X_sample_pca = np.asarray(X_test_pca[sample_indices])
    background_indices = _stratified_indices(
        y_train, background_size, random_state + 1
    )
    background_sparse = X_train[background_indices]
    background_pca = np.asarray(X_train_pca[background_indices])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    plot_files: dict[str, str] = {}
    shap_quality: dict[str, dict[str, Any]] = {}
    model_names = [*MODEL_NAMES, *(f"{name}_pca" for name in MODEL_NAMES)]
    for model_name in model_names:
        is_pca = model_name.endswith("_pca")
        if is_pca:
            samples, model_background = X_sample_pca, background_pca
        else:
            samples = _baseline_input(model_name, X_sample_sparse)
            model_background = _baseline_input(model_name, background_sparse)
        model_path = MODELS / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Required model missing: {model_path}")
        model = joblib.load(model_path)
        names = (
            [f"PC_{index + 1:02d}" for index in range(samples.shape[1])]
            if is_pca
            else feature_names
        )

        shap_diagnostics: dict[str, Any] = {}
        shap_values = _compute_shap(
            model,
            model_name,
            model_background,
            samples,
            shap_diagnostics,
            random_state,
            evaluated_input=None if is_pca else X_sample_sparse,
        )
        native_importance = getattr(
            model, "feature_importances_", np.zeros(samples.shape[1])
        )
        if len(native_importance) != samples.shape[1]:
            raise ValueError(f"Feature importance shape mismatch for {model_name}")
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        shap_quality[model_name] = {
            "method": _explainer_name(model_name),
            "max_mean_abs_shap": float(np.max(mean_abs_shap)) if mean_abs_shap.size else 0.0,
            **shap_diagnostics,
        }
        LOGGER.info("%s: %s done", model_name, _explainer_name(model_name))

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
                    "background_rows": len(model_background),
                    "explanation_scale": _explanation_scale(model_name),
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
        plot_files[model_name] = _save_pdp_ice(
            model, model_name, samples, names, random_state
        )

    result = pd.DataFrame(rows).sort_values(
        ["model", "mean_abs_shap"], ascending=[True, False]
    )
    result.to_csv(OUTPUT / "feature_explanations.csv", index=False)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_run_id": run_id,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "explained_split": "test",
        "sample_rows": len(sample_indices),
        "sample_size_requested": sample_size,
        "background_split": "train",
        "background_rows": len(background_indices),
        "background_size_requested": background_size,
        "random_state": random_state,
        "pdp_ice_response": "predict_proba class 1",
        "pdp_ice_plots": plot_files,
        "baseline_xgboost_input": (
            "dense array with NaN for entries absent from the sparse matrix (XGBoost's missing "
            "value), so SHAP and PDP/ICE use the same input semantics as evaluation"
        ),
        "shap_quality": shap_quality,
    }
    (OUTPUT / "explainability_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return result


# Loads the transformed feature names saved by preprocessing (feature_metadata.json).
# Needed to label SHAP values with real feature names; raises an error if the file is missing.
def json_feature_names() -> list[str]:
    """Load transformed feature names created by the preprocessing pipeline."""
    metadata_path = PROCESSED / "feature_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Feature metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return list(metadata["feature_names"])


# Reduces the explanation table to row counts and the top SHAP feature per model.
# Used for the status dictionary; the full table stays in reports/analysis/feature_explanations.csv.
def summarize_explainability(result: pd.DataFrame) -> dict[str, Any]:
    """Return a compact summary of a :func:`run_explainability` result."""
    top_feature = {
        str(model): str(group.loc[group["mean_abs_shap"].idxmax(), "feature"])
        for model, group in result.groupby("model")
    }
    return {
        "rows": int(len(result)),
        "models": int(result["model"].nunique()),
        "top_shap_feature_by_model": top_feature,
        "reports": [
            "reports/analysis/feature_explanations.csv",
            "reports/analysis/explainability_metadata.json",
            "reports/analysis/<model>_shap_summary.png",
            "reports/analysis/<model>_pdp_ice.png",
        ],
    }


# Runs explainability and returns a status dictionary (never raises for ordinary failures).
def run_explainability_with_status(
    sample_size: int = 200,
    background_size: int = 50,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run explainability and return a structured success/failure status."""
    return run_task(
        "explainability",
        run_explainability,
        sample_size,
        background_size,
        random_state,
        summarize=summarize_explainability,
    )


# Command-line entry point: reads sample sizes and seed, prints one line on success or the error.
# Called when the file is run as `python src/analysis/explainability.py`; returns the exit code.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--background-size", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    configure_logging(verbose=False)
    status = run_explainability_with_status(
        args.sample_size, args.background_size, args.random_state
    )
    summary = status.get("summary", {})
    return report_status(
        status,
        f"Explainability completed: {summary.get('rows', 0)} feature/model rows for "
        f"{summary.get('models', 0)} models; reports -> reports/analysis/feature_explanations.csv",
    )


if __name__ == "__main__":
    sys.exit(main())
