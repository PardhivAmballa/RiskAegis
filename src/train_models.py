"""Baseline and PCA model training.

Inputs: data/processed/X_train.npz and y_train.npy.
Outputs: baseline/PCA joblib models and training JSON metadata under models/,
plus a compact run summary at reports/training_summary.json.
PCA and classifiers fit on training data only; the held-out test matrix is read
only to create PCA-transformed test data and is never used for fitting.

Threshold selection: with --cv-folds K (default 5), each model is also
cross-validated on the training rows before its final fit. Inside every fold
the preprocessor (imputers, scaler, one-hot encoder) and, for PCA models, the
PCA are refitted on that fold's training part only, so held-out fold rows never
influence the transforms used to score them. Out-of-fold scores are saved to
models/oof_scores/<model>.npy and evaluate.py picks each decision threshold
from them. The final models are then fitted on all training rows (with the
preprocessor fitted on all training rows by preprocessing.py); the test set is
used only for the final evaluation.

Partial runs (--models subset)
-------------------------------
When only a subset of models is requested, the PCA artefacts (pca.joblib,
X_train_pca.npy, X_test_pca.npy) are written only if they do
not already exist.  If they already exist from a previous full or partial run
their shapes are validated against the current X_train before reuse.  This
prevents a partial `--models` call from accidentally overwriting PCA artefacts
that were computed with a different training matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    from src.cli_status import configure_logging, report_status, run_task, write_json_report
    from src.preprocessing import build_preprocessor, completed_run_id, load_training_features
except ModuleNotFoundError as exc:  # executed as `python src/train_models.py`
    if exc.name != "src":
        raise
    from cli_status import (  # type: ignore[no-redef]
        configure_logging,
        report_status,
        run_task,
        write_json_report,
    )
    from preprocessing import (  # type: ignore[no-redef]
        build_preprocessor,
        completed_run_id,
        load_training_features,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
CV_FOLDS = 5  # out-of-fold training scores for threshold selection (0 disables)
LOGGER = logging.getLogger("riskaegis.train_models")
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


# Reads the run ID of the preprocessing output that is currently in data/processed/.
# Saved with each model so we know which data it was trained on (None if there is no metadata).
def _preprocessing_run_id() -> str | None:
    """Return the input matrix's preprocessing run ID when available."""
    metadata_path = PROCESSED_DIR / "preprocessing_metadata.json"
    if not metadata_path.exists():
        return None
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("generated_at_utc")


# Loads only the training matrix and labels, and checks they line up and have no missing values.
# Returns (X_train, y_train); validation and test data are deliberately not loaded here.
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


# Creates the five classifiers with fixed settings and class weighting for the ~8% default rate.
# Returns a dict of untrained models; the same settings are reused for the PCA versions.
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


# Trains one model, giving AdaBoost and Gradient Boosting extra weight on the rare default class.
# Those two models have no class_weight option, so balanced sample weights are passed instead.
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


# Returns a matrix's shape and raises a clear error if SciPy reports no shape.
# Small safety helper so later code can read row and column counts without type errors.
def _matrix_shape(matrix: sparse.csr_matrix | np.ndarray) -> tuple[int, ...]:
    """Return a known matrix shape, guarding SciPy's optional shape typing."""
    shape = matrix.shape
    if shape is None:
        raise ValueError("Training and test matrices must have a defined shape")
    return shape


# Makes a SHA-256 fingerprint of the exact training matrix used to fit PCA.
# Lets a later run tell whether saved PCA files were built from the same training data.
def _training_matrix_signature(X_train: sparse.csr_matrix) -> str:
    """Fingerprint the exact sparse training matrix used for PCA."""
    matrix = X_train.tocsr()
    digest = hashlib.sha256()
    for array in (np.asarray(matrix.shape, dtype=np.int64), matrix.indptr, matrix.indices, matrix.data):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


# Fits a 50-component PCA on a fixed random sample of up to 50,000 rows of the matrix given.
# Used for the final PCA and, unchanged, for each cross-validation fold's own PCA.
def _fit_pca(X_train: sparse.csr_matrix, n_components: int = 50) -> PCA:
    """Fit randomized PCA on up to 50,000 rows of ``X_train`` (seed 42); nothing is saved."""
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
    return pca


# Fits the final PCA on the training matrix and saves it as models/pca.joblib.
# Sampling keeps memory use manageable; test rows are never used to fit it.
def fit_sparse_pca(X_train: sparse.csr_matrix, n_components: int = 50) -> PCA:
    """Fit randomized 50-component PCA on up to 50,000 training rows and save it."""
    pca = _fit_pca(X_train, n_components)
    joblib.dump(pca, MODELS_DIR / "pca.joblib")
    return pca


# Applies a fitted PCA to a sparse matrix 10,000 rows at a time.
# Batching avoids turning the whole matrix into a dense array at once, which needs too much RAM.
def transform_in_batches(pca: PCA, matrix: sparse.csr_matrix, batch_size: int = 10_000) -> np.ndarray:
    """Transform sparse data in chunks to reduce peak RAM use."""
    matrix_rows = _matrix_shape(matrix)[0]
    chunks = [
        pca.transform(matrix[start:start + batch_size].toarray())
        for start in range(0, matrix_rows, batch_size)
    ]
    return np.vstack(chunks)


# Reuses saved PCA files when they match the current training data, otherwise fits PCA again.
# Returns the PCA model and train/test PCA arrays; partial runs never overwrite mismatches.
def _ensure_pca_artefacts(
    X_train: sparse.csr_matrix,
    training_signature: str,
    allow_refit: bool,
) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Return (pca, X_train_pca, X_test_pca), reusing saved artefacts when safe.

    Safe reuse requires a matching training-matrix fingerprint and matching
    feature/row shapes for the PCA model and transformed arrays. A partial
    model run refuses to replace any existing but incompatible PCA artefacts.

    On a first run, PCA is fitted on training rows only and both transformed
    arrays are written; the test matrix is only transformed. A full-model run
    may rebuild stale artefacts; partial runs will not overwrite them and
    instead require a full run to reconcile the PCA state.
    """
    pca_path = MODELS_DIR / "pca.joblib"
    train_pca_path = PROCESSED_DIR / "X_train_pca.npy"
    test_pca_path = PROCESSED_DIR / "X_test_pca.npy"

    n_train = _matrix_shape(X_train)[0]
    X_test = sparse.load_npz(PROCESSED_DIR / "X_test.npz").tocsr()
    n_test = _matrix_shape(X_test)[0]
    n_features = _matrix_shape(X_train)[1]

    artifact_paths = (pca_path, train_pca_path, test_pca_path)
    has_any_artifact = any(path.exists() for path in artifact_paths)
    can_reuse = all(path.exists() for path in artifact_paths)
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
            LOGGER.info("Saved PCA training-matrix fingerprint differs; refitting.")
        elif getattr(pca, "n_features_in_", -1) != n_features:
            can_reuse = False
            LOGGER.info(
                "Saved pca.joblib was fitted on %s features but current X_train has %s; refitting.",
                pca.n_features_in_,
                n_features,
            )
        else:
            # Validate row counts of saved transformed arrays.
            X_train_pca = np.load(train_pca_path, mmap_mode="r")
            X_test_pca = np.load(test_pca_path, mmap_mode="r")
            if X_train_pca.shape[0] != n_train or X_test_pca.shape[0] != n_test:
                can_reuse = False
                LOGGER.info("Saved PCA arrays have mismatched row counts; refitting.")
            elif any(array.shape[1] != pca.n_components_ for array in (X_train_pca, X_test_pca)):
                can_reuse = False
                LOGGER.info("Saved PCA arrays have mismatched feature counts; refitting.")
            else:
                LOGGER.info("Reusing saved PCA artefacts (shapes match).")
                # Return full (non-mmap) arrays to avoid issues downstream.
                return pca, np.load(train_pca_path), np.load(test_pca_path)

    if has_any_artifact and not can_reuse and not allow_refit:
        raise RuntimeError(
            "Existing PCA artefacts do not match the current training matrix. "
            "A partial --models run will not overwrite them; run the full training "
            "set to rebuild PCA artefacts safely."
        )

    # (Re)fit PCA from scratch on training rows only.
    LOGGER.info("Fitting PCA on training data ...")
    pca = fit_sparse_pca(X_train)
    X_train_pca = transform_in_batches(pca, X_train)
    X_test_pca = transform_in_batches(pca, X_test)

    np.save(train_pca_path, X_train_pca)
    np.save(test_pca_path, X_test_pca)
    return pca, X_train_pca, X_test_pca


# Where the out-of-fold training scores of one model are saved (models/oof_scores/<key>.npy).
def oof_scores_path(model_key: str) -> Path:
    """Path of the cross-validated training scores used for threshold selection."""
    return MODELS_DIR / "oof_scores" / f"{model_key}.npy"


# Leakage-safe k-fold CV: every fold refits preprocessing and PCA on its own training part only.
# Returns out-of-fold class-1 scores for every training row, for each baseline and PCA model.
def cross_validated_scores(
    features: pd.DataFrame,
    y: np.ndarray,
    numerical: list[str],
    categorical: list[str],
    model_names: list[str],
    folds: int,
    include_pca: bool = True,
) -> dict[str, np.ndarray]:
    """Return {model_key: out-of-fold scores} computed without any fold leakage.

    ``features`` are the raw (untransformed) training rows. For each stratified
    fold (shuffled, seed 42) this:

    1. fits a fresh preprocessor (median imputers + indicators, scaler,
       one-hot encoder) on the fold's training part only;
    2. transforms the fold's held-out part with that fitted preprocessor;
    3. for PCA models, fits a fresh PCA (same settings as the final one) on the
       transformed training part only and transforms the held-out part with it;
    4. fits each model with the final model's settings and imbalance handling
       (recomputed from the fold's labels) and scores the held-out part.

    All models share the same folds and the same per-fold transforms.
    """
    if folds < 2:
        raise ValueError("Cross-validation needs at least 2 folds")
    if len(features) != len(y):
        raise ValueError("Features and labels have different row counts")
    keys = [*model_names, *(f"{name}_pca" for name in model_names if include_pca)]
    scores = {key: np.full(len(y), np.nan, dtype=float) for key in keys}
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for fold, (fit_rows, score_rows) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        preprocessor = build_preprocessor(numerical, categorical)
        X_fit = sparse.csr_matrix(preprocessor.fit_transform(features.iloc[fit_rows]))
        X_score = sparse.csr_matrix(preprocessor.transform(features.iloc[score_rows]))
        y_fit = y[fit_rows]
        matrices = {"": (X_fit, X_score)}
        if include_pca:
            pca = _fit_pca(X_fit)
            matrices["_pca"] = (transform_in_batches(pca, X_fit), transform_in_batches(pca, X_score))
        for name in model_names:
            for suffix, (X_fold_fit, X_fold_score) in matrices.items():
                model = build_baseline_models(y_fit)[name]
                fit_model(model, name, X_fold_fit, y_fit)
                scores[f"{name}{suffix}"][score_rows] = model.predict_proba(X_fold_score)[:, 1]
        LOGGER.info("CV fold %d/%d done (%d models)", fold, folds, len(keys))
    for key, values in scores.items():
        if np.isnan(values).any():
            raise RuntimeError(f"{key}: some training rows received no out-of-fold score")
    return scores


# Runs leakage-safe CV for the requested models, saves each model's scores and returns metadata.
# With folds == 0 it deletes older scores so evaluation never uses stale thresholds.
def run_threshold_cv(
    model_names: list[str],
    y_train: np.ndarray,
    folds: int,
) -> dict[str, dict[str, Any] | None]:
    """Return {model_key: threshold_cv metadata or None} for baseline and PCA keys."""
    keys = [*model_names, *(f"{name}_pca" for name in model_names)]
    if folds == 0:
        for key in keys:
            oof_scores_path(key).unlink(missing_ok=True)
        return {key: None for key in keys}

    start = time.perf_counter()
    features, target, numerical, categorical = load_training_features(PROCESSED_DIR)
    if not np.array_equal(target.to_numpy(), y_train):
        raise ValueError("Rebuilt training rows do not match y_train.npy; re-run preprocessing.py")
    scores = cross_validated_scores(features, y_train, numerical, categorical, model_names, folds)
    duration = round(time.perf_counter() - start, 3)

    entries: dict[str, dict[str, Any] | None] = {}
    for key, values in scores.items():
        path = oof_scores_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, values)
        entries[key] = {
            "folds": folds,
            "random_state": RANDOM_STATE,
            "procedure": (
                "stratified k-fold; preprocessor (and PCA for _pca models) refitted on each "
                "fold's training part only"
            ),
            "oof_scores": path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path),
            "oof_roc_auc": round(float(roc_auc_score(y_train, values)), 6),
            "cv_duration_seconds_all_models": duration,
        }
    return entries


# Trains the PCA version of each requested model on the 50 PCA components of the training data.
# Saves each model and records its training time and run ID in pca_training_metadata.json.
def train_pca_models(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    model_names: list[str] | None = None,
    cv_entries: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Train PCA variants; fit PCA/models on train data, transform test only.

    ``cv_entries`` holds the leakage-safe cross-validation metadata from
    run_threshold_cv (each fold had its own PCA); it is only recorded here.
    """
    models = build_baseline_models(y_train)
    requested = model_names if model_names is not None else list(models)
    full_model_set = set(requested) == set(models)
    training_signature = _training_matrix_signature(X_train)
    pca, X_train_pca, _ = _ensure_pca_artefacts(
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
            "threshold_cv": (cv_entries or {}).get(f"{name}_pca"),
        }
        LOGGER.info("%s_pca: trained and loaded in %.3f seconds -> %s", name, duration, model_path)

    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with (MODELS_DIR / "pca_training_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


# Checks every model file exists and was trained on the given preprocessing run, before reporting.
# Raises an error listing missing or out-of-date models, so reports never mix different runs.
def require_models_from_run(
    run_id: str,
    model_keys: list[str] | tuple[str, ...],
    models_dir: Path | None = None,
) -> None:
    """Raise unless every requested model file exists and was trained on preprocessing run ``run_id``.

    Evaluation and analysis call this before writing any report, so reports can
    never mix models from an older preprocessing run with the current processed
    data. Keys are baseline names (``xgboost``) or PCA names (``xgboost_pca``).
    """
    directory = models_dir or MODELS_DIR
    metadata: dict[str, dict[str, Any]] = {}
    for kind, filename in (("baseline", "training_metadata.json"), ("pca", "pca_training_metadata.json")):
        path = directory / filename
        metadata[kind] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    problems: list[str] = []
    if any(key.endswith("_pca") for key in model_keys):
        pca_run = metadata["pca"].get("pipeline_run_id")
        if not (directory / "pca.joblib").exists():
            problems.append("pca.joblib is missing")
        elif pca_run != run_id:
            problems.append(f"pca.joblib was fitted on preprocessing run {pca_run}")
    for key in model_keys:
        is_pca = key.endswith("_pca")
        base = key.removesuffix("_pca")
        if not (directory / f"{key}.joblib").exists():
            problems.append(f"{key}.joblib is missing")
            continue
        entry = metadata["pca" if is_pca else "baseline"].get("models", {}).get(base, {})
        trained_on = entry.get("preprocessing_run_id")
        if trained_on != run_id:
            problems.append(f"{key}.joblib was trained on preprocessing run {trained_on}")
    if problems:
        raise RuntimeError(
            f"Saved models do not match the current preprocessing run {run_id}: "
            + "; ".join(problems)
            + ". Run `python src/train_models.py` after preprocessing before generating reports."
        )


# Main training step: trains the baseline models, saves them, then trains the PCA versions.
# Returns the training metadata (settings, times, run ID) that is also written to models/.
def train_models(
    model_names: tuple[str, ...] | list[str] | None = None,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Train baseline and PCA models on the saved training matrix.

    Every model is fitted on the same training rows (data/processed/X_train.npz).
    With ``cv_folds`` >= 2, each model also gets out-of-fold training scores for
    threshold selection in evaluate.py; ``cv_folds=0`` skips that (evaluation
    then uses the 0.5 threshold). The test matrix is never used for fitting.
    """
    if cv_folds == 1 or cv_folds < 0:
        raise ValueError("cv_folds must be 0 (disabled) or at least 2")
    # Refuse to train on half-written or missing preprocessing output.
    completed_run_id(PROCESSED_DIR)
    X_train, y_train = load_training_data()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models = build_baseline_models(y_train)
    requested = list(model_names or AVAILABLE_MODELS)
    unknown = sorted(set(requested).difference(AVAILABLE_MODELS))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")

    # Leakage-safe threshold CV first (per-fold preprocessing and PCA), then the final fits.
    cv_entries = run_threshold_cv(requested, y_train, cv_folds)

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
        "threshold_selection": (
            f"{cv_folds}-fold stratified cross-validation on training rows (out-of-fold scores); "
            "preprocessing and PCA refitted inside every fold"
            if cv_folds else "disabled (evaluation uses the 0.5 threshold)"
        ),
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
            "threshold_cv": cv_entries[name],
        }
        LOGGER.info("%s: trained and loaded in %.3f seconds -> %s", name, duration_seconds, model_path)

    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)

    pca_results = train_pca_models(X_train, y_train, requested, cv_entries)
    results["pca"] = pca_results
    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)

    write_training_summary(results, requested)
    return results


# Condenses the full training metadata into a short per-model report under reports/.
# Keeps model parameters out so the summary stays readable; models/ holds the full detail.
def summarize_training(results: dict[str, Any], requested: list[str] | None = None) -> dict[str, Any]:
    """Return a compact summary of a :func:`train_models` result."""
    names = list(requested or results.get("models", {}))
    pca = results.get("pca", {})

    def _entry(entry: dict[str, Any]) -> dict[str, Any]:
        summary = {key: entry.get(key) for key in ("status", "duration_seconds", "artifact")}
        cv = entry.get("threshold_cv") or {}
        summary["cv_oof_roc_auc"] = cv.get("oof_roc_auc")
        summary["cv_duration_seconds_all_models"] = cv.get("cv_duration_seconds_all_models")
        return summary

    return {
        "generated_at_utc": results.get("generated_at_utc"),
        "pipeline_run_id": results.get("pipeline_run_id"),
        "train_rows": results.get("train_rows"),
        "train_columns": results.get("train_columns"),
        "train_class_counts": results.get("train_class_counts"),
        "threshold_selection": results.get("threshold_selection"),
        "models_trained_this_run": names,
        "baseline_models": {
            name: _entry(results.get("models", {}).get(name, {})) for name in names
        },
        "pca_models": {
            f"{name}_pca": _entry(pca.get("models", {}).get(name, {})) for name in names
        },
        "pca_components": pca.get("n_components"),
        "pca_explained_variance_ratio": pca.get("explained_variance_ratio"),
        "full_metadata": ["models/training_metadata.json", "models/pca_training_metadata.json"],
    }


# Writes reports/training_summary.json (creating reports/ if needed) and returns its path.
def write_training_summary(results: dict[str, Any], requested: list[str] | None = None) -> Path:
    """Save the compact training summary report."""
    return write_json_report(
        REPORTS_DIR / "training_summary.json", summarize_training(results, requested)
    )


# Builds the command-line parser for this script (an optional --models list for partial runs).
# Returns the parser; the allowed choices are the five known model names.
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
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
        help=f"Folds for out-of-fold threshold scores (default {CV_FOLDS}; 0 disables)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-model progress to stderr",
    )
    return parser


# Runs training and returns a status dictionary (never raises for ordinary failures).
# status["summary"] mirrors reports/training_summary.json; status["error"] is set on failure.
def run_training(model_names: list[str] | None = None, cv_folds: int = CV_FOLDS) -> dict[str, Any]:
    """Train models and return a structured success/failure status."""
    requested = list(model_names or AVAILABLE_MODELS)
    return run_task(
        "train_models",
        train_models,
        model_names,
        cv_folds,
        summarize=lambda results: summarize_training(results, requested),
    )


# Command-line entry point: prints one line on success, the error and traceback on failure.
# Returns the process exit code (0 success, 1 failure).
def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_logging(args.verbose)
    status = run_training(args.models, args.cv_folds)
    count = len(status.get("summary", {}).get("models_trained_this_run", []))
    return report_status(
        status,
        f"All training completed: {count} baseline + {count} PCA models saved to models/; "
        "summary -> reports/training_summary.json",
    )


if __name__ == "__main__":
    sys.exit(main())
