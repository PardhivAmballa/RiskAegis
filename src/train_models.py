"""Baseline and PCA model training.

Inputs: data/processed/X_train.npz and y_train.npy.
Outputs: baseline/PCA joblib models and training JSON metadata under models/.
PCA and classifiers fit on training data only; the held-out test matrix is read
only to create PCA-transformed test data and is never used for fitting.

Validation split (X_val / y_val) is also PCA-transformed and saved here so
evaluate.py can select thresholds without touching the test set.

Partial runs (--models subset)
-------------------------------
When only a subset of models is requested, the PCA artefacts (pca.joblib,
X_train_pca.npy, X_val_pca.npy, X_test_pca.npy) are written only if they do
not already exist.  If they already exist from a previous full or partial run
their shapes are validated against the current X_train before reuse.  This
prevents a partial `--models` call from accidentally overwriting PCA artefacts
that were computed with a different training matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy import sparse
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42
AVAILABLE_MODELS = (
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
)
IMBALANCE_HANDLING = {
    "decision_tree": "class_weight='balanced'",
    "random_forest": "class_weight='balanced_subsample'",
    "adaboost": "class-balanced initial sample weights",
    "gradient_boosting": "inverse-frequency sample weights",
    "xgboost": "scale_pos_weight=negative_count/positive_count",
}


def _preprocessing_run_id() -> str | None:
    """Return the input matrix's preprocessing run ID when available."""
    metadata_path = PROCESSED_DIR / "preprocessing_metadata.json"
    if not metadata_path.exists():
        return None
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("generated_at_utc")


def load_training_data() -> tuple[sparse.csr_matrix, np.ndarray]:
    """Load and validate only the training split.

    Returns: CSR shape (N_train, 313) full-data matrix and 1-D binary target.
    The validation and test splits are intentionally never loaded or fitted here.
    """
    X_path = PROCESSED_DIR / "X_train.npz"
    y_path = PROCESSED_DIR / "y_train.npy"
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            "Missing processed training artifacts. Run preprocessing.py first."
        )

    X_train = sparse.load_npz(X_path).tocsr()
    y_train = np.load(y_path)
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("X_train and y_train contain different row counts")
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Training target must contain binary values 0 and 1")
    if np.isnan(X_train.data).any():
        raise ValueError("Training matrix contains missing values")
    return X_train, y_train


def build_baseline_models(y_train: np.ndarray) -> dict[str, Any]:
    """Create fixed-seed classifiers.

    Decision Tree/Random Forest use built-in balanced weights; AdaBoost and
    Gradient Boosting receive balanced initial sample weights; XGBoost uses
    scale_pos_weight.
    """
    negative_count = int(np.sum(y_train == 0))
    positive_count = int(np.sum(y_train == 1))
    scale_pos_weight = negative_count / positive_count

    return {
        "decision_tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
            max_depth=8,
            min_samples_leaf=20,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "adaboost": AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def fit_model(model: Any, name: str, X: sparse.csr_matrix | np.ndarray, y: np.ndarray) -> None:
    """Fit using explicit imbalance handling where model APIs support it."""
    if name in {"adaboost", "gradient_boosting"}:
        negative = int(np.sum(y == 0))
        positive = int(np.sum(y == 1))
        if not negative or not positive:
            raise ValueError("Training labels must contain both classes 0 and 1")
        weights = np.where(y == 1, negative / positive, 1.0)
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)


def _matrix_shape(matrix: sparse.csr_matrix | np.ndarray) -> tuple[int, ...]:
    """Return a known matrix shape, guarding SciPy's optional shape typing."""
    shape = matrix.shape
    if shape is None:
        raise ValueError("Training and test matrices must have a defined shape")
    return shape


def _training_matrix_signature(X_train: sparse.csr_matrix) -> str:
    """Fingerprint the exact sparse training matrix used for PCA."""
    matrix = X_train.tocsr()
    digest = hashlib.sha256()
    for array in (np.asarray(matrix.shape, dtype=np.int64), matrix.indptr, matrix.indices, matrix.data):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def fit_sparse_pca(X_train: sparse.csr_matrix, n_components: int = 50) -> PCA:
    """Fit randomized 50-component PCA using only 50,000 training rows.

    The validation and test matrices are not used for fitting; batch
    transformation limits peak RAM.
    """
    train_rows = _matrix_shape(X_train)[0]
    fit_size = min(50_000, train_rows)
    rng = np.random.default_rng(RANDOM_STATE)
    fit_indices = rng.choice(train_rows, size=fit_size, replace=False)
    X_fit = X_train[fit_indices].toarray()
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
    )
    pca.fit(X_fit)
    joblib.dump(pca, MODELS_DIR / "pca.joblib")
    return pca


def transform_in_batches(pca: PCA, matrix: sparse.csr_matrix, batch_size: int = 10_000) -> np.ndarray:
    """Transform sparse data in chunks to reduce peak RAM use."""
    matrix_rows = _matrix_shape(matrix)[0]
    chunks = [
        pca.transform(matrix[start:start + batch_size].toarray())
        for start in range(0, matrix_rows, batch_size)
    ]
    return np.vstack(chunks)


def _ensure_pca_artefacts(
    X_train: sparse.csr_matrix,
    training_signature: str,
    allow_refit: bool,
) -> tuple[PCA, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pca, X_train_pca, X_val_pca, X_test_pca), reusing saved artefacts when safe.

    Safe reuse requires a matching training-matrix fingerprint and matching
    feature/row shapes for the PCA model and transformed arrays. A partial
    model run refuses to replace any existing but incompatible PCA artefacts.

    On a first run, PCA is fitted and all transformed arrays are written. A
    full-model run may rebuild stale artefacts; partial runs will not overwrite
    them and instead require a full run to reconcile the PCA state.
    """
    pca_path = MODELS_DIR / "pca.joblib"
    train_pca_path = PROCESSED_DIR / "X_train_pca.npy"
    val_pca_path = PROCESSED_DIR / "X_val_pca.npy"
    test_pca_path = PROCESSED_DIR / "X_test_pca.npy"

    n_train = _matrix_shape(X_train)[0]
    X_val = sparse.load_npz(PROCESSED_DIR / "X_val.npz").tocsr()
    X_test = sparse.load_npz(PROCESSED_DIR / "X_test.npz").tocsr()
    n_val = _matrix_shape(X_val)[0]
    n_test = _matrix_shape(X_test)[0]
    n_features = _matrix_shape(X_train)[1]

    artifact_paths = (pca_path, train_pca_path, val_pca_path, test_pca_path)
    has_any_artifact = any(path.exists() for path in artifact_paths)
    can_reuse = (
        pca_path.exists()
        and train_pca_path.exists()
        and val_pca_path.exists()
        and test_pca_path.exists()
    )
    if can_reuse:
        metadata_path = MODELS_DIR / "pca_training_metadata.json"
        saved_signature = None
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as handle:
                saved_signature = json.load(handle).get("training_matrix_sha256")
        pca = joblib.load(pca_path)
        # Validate: PCA was fitted on the same feature space.
        if saved_signature != training_signature:
            can_reuse = False
            print("[pca] Saved PCA training-matrix fingerprint differs; refitting.")
        elif getattr(pca, "n_features_in_", -1) != n_features:
            can_reuse = False
            print(
                f"[pca] Saved pca.joblib was fitted on {pca.n_features_in_} features "
                f"but current X_train has {n_features}; refitting."
            )
        else:
            # Validate row counts of saved transformed arrays.
            X_train_pca = np.load(train_pca_path, mmap_mode="r")
            X_val_pca = np.load(val_pca_path, mmap_mode="r")
            X_test_pca = np.load(test_pca_path, mmap_mode="r")
            if X_train_pca.shape[0] != n_train or X_val_pca.shape[0] != n_val or X_test_pca.shape[0] != n_test:
                can_reuse = False
                print("[pca] Saved PCA arrays have mismatched row counts; refitting.")
            elif any(array.shape[1] != pca.n_components_ for array in (X_train_pca, X_val_pca, X_test_pca)):
                can_reuse = False
                print("[pca] Saved PCA arrays have mismatched feature counts; refitting.")
            else:
                print("[pca] Reusing saved PCA artefacts (shapes match).")
                # Return full (non-mmap) arrays to avoid issues downstream.
                return pca, np.load(train_pca_path), np.load(val_pca_path), np.load(test_pca_path)

    if has_any_artifact and not can_reuse and not allow_refit:
        raise RuntimeError(
            "Existing PCA artefacts do not match the current training matrix. "
            "A partial --models run will not overwrite them; run the full training "
            "set to rebuild PCA artefacts safely."
        )

    # (Re)fit PCA from scratch.
    print("[pca] Fitting PCA on training data …")
    pca = fit_sparse_pca(X_train)
    X_train_pca = transform_in_batches(pca, X_train)
    X_val_pca = transform_in_batches(pca, X_val)
    X_test_pca = transform_in_batches(pca, X_test)

    np.save(train_pca_path, X_train_pca)
    np.save(val_pca_path, X_val_pca)
    np.save(test_pca_path, X_test_pca)
    return pca, X_train_pca, X_val_pca, X_test_pca


def train_pca_models(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Train PCA variants; fit PCA/models on train data, transform val+test only."""
    models = build_baseline_models(y_train)
    requested = model_names if model_names is not None else list(models)
    full_model_set = set(requested) == set(models)
    training_signature = _training_matrix_signature(X_train)
    pca, X_train_pca, _, _ = _ensure_pca_artefacts(
        X_train,
        training_signature=training_signature,
        allow_refit=full_model_set,
    )

    model_results: dict[str, Any] = {}
    results: dict[str, Any] = {
        "method": "PCA randomized",
        "n_components": int(X_train_pca.shape[1]),
        "random_state": RANDOM_STATE,
        "pipeline_run_id": _preprocessing_run_id(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "training_fit_size": int(min(50_000, _matrix_shape(X_train)[0])),
        "training_matrix_sha256": training_signature,
        "models": model_results,
    }
    pca_metadata_path = MODELS_DIR / "pca_training_metadata.json"
    if pca_metadata_path.exists():
        with pca_metadata_path.open("r", encoding="utf-8") as handle:
            existing_pca = json.load(handle)
        existing_models = existing_pca.get("models", {})
        if not isinstance(existing_models, dict):
            raise ValueError("PCA training metadata 'models' must be an object")
        model_results.update(existing_models)
        results["models"] = model_results

    for name in requested:
        model = models[name]
        start = time.perf_counter()
        fit_model(model, name, X_train_pca, y_train)
        duration = time.perf_counter() - start
        model_path = MODELS_DIR / f"{name}_pca.joblib"
        joblib.dump(model, model_path)
        joblib.load(model_path)
        model_results[name] = {
            "status": "trained_and_loaded",
            "duration_seconds": round(duration, 3),
            "artifact": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "imbalance_handling": IMBALANCE_HANDLING[name],
            "preprocessing_run_id": _preprocessing_run_id(),
        }
        print(f"{name}_pca: trained and loaded in {duration:.3f} seconds -> {model_path}")

    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with (MODELS_DIR / "pca_training_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


def train_models(model_names: tuple[str, ...] | list[str] | None = None) -> dict[str, Any]:
    """Train baseline models on the saved Phase 1 training matrix."""
    X_train, y_train = load_training_data()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models = build_baseline_models(y_train)
    requested = list(model_names or AVAILABLE_MODELS)
    unknown = sorted(set(requested).difference(AVAILABLE_MODELS))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")

    model_results: dict[str, Any] = {}
    results: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "pipeline_run_id": _preprocessing_run_id(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "data_source": "data/processed/X_train.npz",
        "train_rows": int(_matrix_shape(X_train)[0]),
        "train_columns": int(_matrix_shape(X_train)[1]),
        "train_class_counts": {
            str(int(label)): int(count)
            for label, count in zip(*np.unique(y_train, return_counts=True))
        },
        "models": model_results,
    }
    metadata_path = MODELS_DIR / "training_metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        existing_models = existing.get("models", {})
        if not isinstance(existing_models, dict):
            raise ValueError("Training metadata 'models' must be an object")
        model_results.update(existing_models)
        results["models"] = model_results

    for name in requested:
        model = models[name]
        start = time.perf_counter()
        fit_model(model, name, X_train, y_train)
        duration_seconds = time.perf_counter() - start

        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)
        loaded = joblib.load(model_path)
        if not hasattr(loaded, "predict"):
            raise RuntimeError(f"Saved model cannot be loaded for {name}")

        model_results[name] = {
            "status": "trained_and_loaded",
            "duration_seconds": round(duration_seconds, 3),
            "artifact": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "parameters": model.get_params(),
            "imbalance_handling": IMBALANCE_HANDLING[name],
            "preprocessing_run_id": _preprocessing_run_id(),
        }
        print(
            f"{name}: trained and loaded in {duration_seconds:.3f} seconds "
            f"-> {model_path}"
        )

    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)

    pca_results = train_pca_models(X_train, y_train, requested)
    results["pca"] = pca_results
    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train baseline Home Credit classifiers"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(AVAILABLE_MODELS),
        default=None,
        help="Optional subset of baseline models",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    print(json.dumps(train_models(args.models), indent=2, default=str))
