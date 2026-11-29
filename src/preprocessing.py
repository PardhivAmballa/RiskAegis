"""Home Credit preprocessing.

Inputs: data/raw/application_train.csv (read only; never modified).
Outputs under data/processed/: the 200,000-applicant stratified subset
(application_train_200k.csv), selected_features.json, CSR matrices, NumPy
targets/IDs, the fitted ColumnTransformer, and JSON metadata.

Order: stratified sample of 200,000 applicants -> 80 selected original
features (src/feature_selection.py) -> stratified 80/20 split (160,000 /
40,000) -> preprocessor fitted on training rows only -> test rows transformed
without refitting.

Inference path
--------------
``apply_feature_handling`` is the only function called at inference time
(by ``src/predict.py``).  It is deterministic, requires no fitted state, and
does NOT require ``TARGET`` or ``SK_ID_CURR``.

``prepare_features`` is the training-time entry point. It also accepts
unlabelled rows when inference callers explicitly set ``require_target=False``.
By default, it requires a target and returns ``(features, target, ids_or_None)``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


try:
    from src.cli_status import report_status, run_task
    from src.feature_selection import (
        SELECTED_FEATURES,
        select_features,
        selection_report,
        validate_selection,
    )
except ModuleNotFoundError as exc:  # executed as `python src/preprocessing.py`
    if exc.name != "src":
        raise
    from cli_status import report_status, run_task  # type: ignore[no-redef]
    from feature_selection import (  # type: ignore[no-redef]
        SELECTED_FEATURES,
        select_features,
        selection_report,
        validate_selection,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "application_train.csv"
DESCRIPTION_FILE = "HomeCredit_columns_description.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42
N_APPLICANTS = 200_000  # stratified applicant subset used for every model
TEST_SIZE = 0.20  # 160,000 training / 40,000 test applicants
EMPLOYMENT_PLACEHOLDER = 365243
# Exists only while preprocess_application_data() is running (gitignored with data/processed/*).
IN_PROGRESS_MARKER = ".preprocessing_in_progress"
# Files every later step (training, evaluation, analysis) reads from data/processed/.
REQUIRED_PROCESSED_FILES = (
    "X_train.npz", "X_test.npz",
    "y_train.npy", "y_test.npy",
    "preprocessor.joblib", "feature_metadata.json", "preprocessing_metadata.json",
)
# Written by the earlier 70/10/20 pipeline; removed so they are never mixed with an 80/20 run.
STALE_VALIDATION_FILES = (
    "X_val.npz", "y_val.npy", "applicant_ids_val.npy", "X_val_pca.npy",
)


# Reads application_train.csv and checks applicant IDs are unique and TARGET is only 0 or 1.
# Returns the full table as a DataFrame (or only the first nrows rows for a quick test run).
def load_application_data(path: Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load and validate the 122-column application table.

    Returns: DataFrame; nrows=None reads the full dataset.
    Guards: SK_ID_CURR must be present, unique, and non-missing; TARGET binary.
    """
    data_path = path or RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Home Credit training file not found: {data_path}")

    data = pd.read_csv(data_path, nrows=nrows)
    required = {"SK_ID_CURR", "TARGET"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data["SK_ID_CURR"].isna().any():
        raise ValueError("SK_ID_CURR contains missing values")
    if data["SK_ID_CURR"].duplicated().any():
        raise ValueError("SK_ID_CURR contains duplicate applicant IDs")
    if set(data["TARGET"].dropna().unique()) - {0, 1}:
        raise ValueError("TARGET must contain only 0 and 1")
    if data["TARGET"].isna().any():
        raise ValueError("TARGET contains missing values")
    return data


# Splits the raw table into model features, the TARGET labels and the SK_ID_CURR applicant IDs.
# IDs and TARGET are kept out of the features so the model can never learn from them.
def prepare_features(
    data: pd.DataFrame,
    require_target: bool = True,
) -> tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
    """Separate IDs/target and return model features.

    SK_ID_CURR and TARGET are never model inputs. DAYS_EMPLOYED=365243 is
    converted to missing and retained as DAYS_EMPLOYED_IS_PLACEHOLDER.

    Parameters
    ----------
    data:
        Input DataFrame.  For training it must contain ``TARGET`` and
        ``SK_ID_CURR``.  For inference it may omit ``TARGET`` (and optionally
        ``SK_ID_CURR``).
    require_target:
        If ``True`` (the default for training callers) a missing ``TARGET``
        column raises ``ValueError``.  Set to ``False`` only when calling
        from inference code that deliberately supplies unlabelled rows.

    Returns
    -------
    features : pd.DataFrame
        Feature DataFrame without IDs or target.
    target : pd.Series or None
        Binary target series, or ``None`` when ``TARGET`` is absent.
    applicant_ids : pd.Series or None
        ``SK_ID_CURR`` series, or ``None`` when the column is absent.
    """
    if require_target and "TARGET" not in data.columns:
        raise ValueError(
            "TARGET column is required for training. "
            "Pass require_target=False for inference on unlabelled data."
        )

    applicant_ids: Optional[pd.Series] = None
    if "SK_ID_CURR" in data.columns:
        applicant_ids = data["SK_ID_CURR"].copy()

    target: Optional[pd.Series] = None
    drop_cols = [c for c in ("SK_ID_CURR", "TARGET") if c in data.columns]
    if "TARGET" in data.columns:
        target = data["TARGET"].astype("int8").copy()

    features = apply_feature_handling(data.drop(columns=drop_cols))
    return features, target, applicant_ids


# Turns the DAYS_EMPLOYED = 365243 placeholder into a missing value plus a 0/1 flag column.
# Shared by training and prediction so new applicants are treated exactly like training data.
def apply_feature_handling(features: pd.DataFrame) -> pd.DataFrame:
    """Apply the deterministic (non-fitted) feature handling.

    Shared by training (via prepare_features) and inference (src/predict.py),
    so both paths derive DAYS_EMPLOYED_IS_PLACEHOLDER identically. Does not
    require SK_ID_CURR or TARGET.
    """
    features = features.copy()

    if "DAYS_EMPLOYED" in features:
        features["DAYS_EMPLOYED_IS_PLACEHOLDER"] = (
            features["DAYS_EMPLOYED"] == EMPLOYMENT_PLACEHOLDER
        ).astype("int8")
        features.loc[
            features["DAYS_EMPLOYED"] == EMPLOYMENT_PLACEHOLDER,
            "DAYS_EMPLOYED",
        ] = np.nan

    return features


# Sorts the feature columns into numeric columns and text (categorical) columns.
# Returns two lists of names, which decide how each column is imputed and encoded.
def identify_feature_types(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical model columns."""
    numerical = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = features.select_dtypes(exclude=["number"]).columns.tolist()
    return numerical, categorical


# Builds the preprocessing recipe: median + scaling for numbers, 'missing' + one-hot for text.
# Returns an unfitted ColumnTransformer; it is fitted on training rows only to avoid leakage.
def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build training-fitted imputers, encoder, and numerical scaler."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="__MISSING__"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


# Names the saved applicant subset, e.g. application_train_200k.csv for 200,000 applicants.
def sample_csv_name(n_applicants: int) -> str:
    """File name for the saved applicant subset."""
    size = f"{n_applicants // 1000}k" if n_applicants % 1000 == 0 else str(n_applicants)
    return f"application_train_{size}.csv"


# Draws a reproducible, TARGET-stratified subset of applicants (never just the first rows).
# Returns the whole table unchanged only when the requested size equals the table size.
def stratified_sample(data: pd.DataFrame, n_applicants: int) -> pd.DataFrame:
    """Select ``n_applicants`` rows, stratified on TARGET with ``RANDOM_STATE``."""
    if n_applicants > len(data):
        raise ValueError(
            f"Cannot sample {n_applicants:,} applicants from {len(data):,} rows"
        )
    if n_applicants == len(data):
        return data.copy()
    sample, _ = train_test_split(
        data,
        train_size=n_applicants,
        stratify=data["TARGET"],
        random_state=RANDOM_STATE,
    )
    if sample["SK_ID_CURR"].duplicated().any():
        raise ValueError("Sampled applicants contain duplicate SK_ID_CURR values")
    return sample


# Counts and shares of TARGET = 0/1, used to show stratification was preserved at every step.
def target_distribution(target: pd.Series) -> dict[str, object]:
    """Return {'rows', 'counts', 'default_rate'} for a TARGET series."""
    counts = target.value_counts().sort_index()
    return {
        "rows": int(len(target)),
        "counts": {str(int(label)): int(count) for label, count in counts.items()},
        "default_rate": round(float(target.mean()), 6),
    }


# Raises if a transformed matrix contains NaN or infinite values (imputation must remove them).
def _require_finite(name: str, matrix: sparse.csr_matrix) -> None:
    if not np.isfinite(matrix.data).all():
        raise ValueError(f"{name} contains missing or infinite values after preprocessing")


# Removes files from an older 70/10/20 run (validation split) so they cannot be mixed with this run.
# Returns the names of the files it removed.
def _remove_stale_validation_files() -> list[str]:
    removed = []
    for name in STALE_VALIDATION_FILES:
        path = PROCESSED_DIR / name
        if path.exists():
            path.unlink()
            removed.append(name)
    return removed


# Saves the train/test matrices, labels, IDs, fitted preprocessor and all metadata to data/processed/.
# The metadata records the sampling, the 80 selected features and the split, for later steps and the UI.
def save_artifacts(
    preprocessor: ColumnTransformer,
    X_train: sparse.spmatrix,
    X_test: sparse.spmatrix,
    y_train: pd.Series,
    y_test: pd.Series,
    applicant_ids_train: pd.Series,
    applicant_ids_test: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
    feature_names: list[str],
    dataset_info: dict[str, object],
    selection: dict[str, object],
) -> None:
    """Persist reusable outputs.

    X_train/X_test are CSR float matrices; y and applicant arrays are 1-D
    NumPy arrays; preprocessor.joblib is fitted only on training data.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(PROCESSED_DIR / "X_train.npz", sparse.csr_matrix(X_train))
    sparse.save_npz(PROCESSED_DIR / "X_test.npz", sparse.csr_matrix(X_test))
    np.save(PROCESSED_DIR / "y_train.npy", y_train.to_numpy())
    np.save(PROCESSED_DIR / "y_test.npy", y_test.to_numpy())
    np.save(PROCESSED_DIR / "applicant_ids_train.npy", applicant_ids_train.to_numpy())
    np.save(PROCESSED_DIR / "applicant_ids_test.npy", applicant_ids_test.to_numpy())
    joblib.dump(preprocessor, PROCESSED_DIR / "preprocessor.joblib")
    (PROCESSED_DIR / "selected_features.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    n_transformed = int(X_train.shape[1])
    train_ids = set(applicant_ids_train.tolist())
    test_ids = set(applicant_ids_test.tolist())
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "dataset": dataset_info,
        "test_size": TEST_SIZE,
        "split": {
            "method": "stratified train/test split on TARGET (no separate validation split)",
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "train_target": target_distribution(y_train),
            "test_target": target_distribution(y_test),
            "unique_train_ids": len(train_ids),
            "unique_test_ids": len(test_ids),
            "train_test_id_overlap": len(train_ids & test_ids),
            "threshold_note": (
                "Decision thresholds are chosen from cross-validated (out-of-fold) predictions "
                "on the training rows in train_models.py; the test rows are never used for this."
            ),
        },
        "target": "TARGET",
        "target_definition": (
            "1 indicates payment difficulties in early installments; "
            "not necessarily a confirmed charge-off"
        ),
        "applicant_id": "SK_ID_CURR",
        "employment_placeholder": EMPLOYMENT_PLACEHOLDER,
        "employment_placeholder_indicator": "DAYS_EMPLOYED_IS_PLACEHOLDER",
        "numerical_imputation": "training median with missing indicators",
        "categorical_imputation": "training-fit __MISSING__ category before one-hot encoding",
        "original_feature_count": selection["original_feature_count"],
        "selected_feature_count": selection["selected_feature_count"],
        "selected_features": selection["selected_features"],
        "excluded_features": selection["excluded_features"],
        "selected_numerical_count": len([f for f in numerical_features if f != "DAYS_EMPLOYED_IS_PLACEHOLDER"]),
        "selected_categorical_count": len(categorical_features),
        "derived_features": ["DAYS_EMPLOYED_IS_PLACEHOLDER"],
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "transformed_feature_names": feature_names,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "transformed_columns": n_transformed,
    }
    with (PROCESSED_DIR / "preprocessing_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    feature_metadata = {
        "selected_original_features": selection["selected_features"],
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "feature_names": feature_names,
        "transformed_feature_count": n_transformed,
        "excluded_features": ["SK_ID_CURR", "TARGET", *selection["excluded_features"]],
    }
    with (PROCESSED_DIR / "feature_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(feature_metadata, handle, indent=2)

    # Keep artifact_manifest in sync with actual shapes.
    manifest = {
        dataset_info["sample_file"]: (
            f"{dataset_info['selected_rows']:,} stratified applicants, all original columns"
        ),
        "selected_features.json": "the 80 selected original features, groups and exclusion reasons",
        "X_train.npz": f"scipy CSR sparse matrix; shape ({X_train.shape[0]}, {n_transformed})",
        "X_test.npz": f"scipy CSR sparse matrix; shape ({X_test.shape[0]}, {n_transformed})",
        "X_train_pca.npy": f"NumPy float array; shape ({X_train.shape[0]}, 50) — written by train_models.py",
        "X_test_pca.npy": f"NumPy float array; shape ({X_test.shape[0]}, 50) — written by train_models.py",
        "y_train.npy": f"NumPy int8 target; shape ({X_train.shape[0]},)",
        "y_test.npy": f"NumPy int8 target; shape ({X_test.shape[0]},)",
        "applicant_ids_train.npy": f"NumPy SK_ID_CURR array; shape ({X_train.shape[0]},)",
        "applicant_ids_test.npy": f"NumPy SK_ID_CURR array; shape ({X_test.shape[0]},)",
        "preprocessor.joblib": "fitted sklearn ColumnTransformer; training data only",
        "preprocessing_metadata.json": "sampling, split, target, placeholder, and feature metadata",
        "feature_metadata.json": "selected/transformed feature names and excluded columns",
        "leakage_guard": "SK_ID_CURR and TARGET excluded from model inputs",
    }
    with (PROCESSED_DIR / "artifact_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


# Runs the whole preprocessing step: sample 200k applicants, keep 80 features, split 80/20,
# fit on train only, check and save. Marks the run 'in progress' until every file is saved.
def preprocess_application_data(
    nrows: int | None = None,
    n_applicants: int = N_APPLICANTS,
) -> dict[str, object]:
    """Run Home Credit preprocessing and persist all reusable outputs.

    Order (leakage-safe)
    --------------------
    1. Load the full raw table (the raw CSV is only read, never changed).
    2. Draw ``n_applicants`` applicants by TARGET-stratified sampling (seed 42)
       and save them to data/processed/application_train_<n>.csv.
    3. Keep the 80 selected original features (src/feature_selection.py).
    4. Stratified 80/20 train/test split (seed 42).
    5. Fit the preprocessor (imputers, scaler, encoder) on training rows only;
       transform test rows without refitting.
    6. Check shapes, finiteness, ID uniqueness and train/test ID overlap, then save.

    While this runs, data/processed/.preprocessing_in_progress exists, so
    training, evaluation and analysis refuse to start (see completed_run_id).
    It is removed only after every artifact and the metadata have been saved.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    marker = PROCESSED_DIR / IN_PROGRESS_MARKER
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")

    data = load_application_data(nrows=nrows)
    original_rows = len(data)
    original_features = [c for c in data.columns if c not in ("SK_ID_CURR", "TARGET")]
    validate_selection(data.columns)

    # --- Step 1: reproducible stratified sample of applicants ---
    sample = stratified_sample(data, n_applicants)
    sample_file = sample_csv_name(n_applicants)
    sample.to_csv(PROCESSED_DIR / sample_file, index=False)

    # --- Step 2: keep the 80 selected original features ---
    features, target, applicant_ids = prepare_features(select_features(sample))
    if target is None or applicant_ids is None:
        raise ValueError("Sampled data must contain TARGET and SK_ID_CURR")
    numerical_features, categorical_features = identify_feature_types(features)

    # --- Step 3: stratified 80/20 train/test split ---
    (
        features_train,
        features_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
    ) = train_test_split(
        features,
        target,
        applicant_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    if set(ids_train) & set(ids_test):
        raise ValueError("Training and test sets share applicant IDs")

    # --- Step 4: fit preprocessor on training rows only ---
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    X_train = sparse.csr_matrix(preprocessor.fit_transform(features_train))
    X_test = sparse.csr_matrix(preprocessor.transform(features_test))

    train_shape = X_train.shape
    test_shape = X_test.shape
    if train_shape is None or test_shape is None:
        raise ValueError("Preprocessed matrices must have defined shapes")
    if train_shape[1] != test_shape[1]:
        raise ValueError("Training and test matrices have different feature counts")
    _require_finite("X_train", X_train)
    _require_finite("X_test", X_test)

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except AttributeError:
        feature_names = [f"{index}" for index in range(train_shape[1])]

    dataset_info = {
        "source_file": "data/raw/application_train.csv",
        "original_rows": original_rows,
        "original_feature_count": len(original_features),
        "selected_rows": int(len(sample)),
        "sample_file": sample_file,
        "sampling_method": "stratified random sample without replacement (sklearn train_test_split)",
        "sampling_target": "TARGET",
        "random_state": RANDOM_STATE,
        "unique_selected_ids": int(sample["SK_ID_CURR"].nunique()),
        "target_before_sampling": target_distribution(data["TARGET"]),
        "target_after_sampling": target_distribution(sample["TARGET"]),
    }
    selection = selection_report(RAW_DATA_PATH.parent / DESCRIPTION_FILE)

    removed = _remove_stale_validation_files()
    save_artifacts(
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        numerical_features,
        categorical_features,
        feature_names,
        dataset_info,
        selection,
    )
    # All outputs are written: later pipeline steps may now use this run.
    marker.unlink(missing_ok=True)

    return {
        "original_rows": original_rows,
        "selected_rows": int(len(sample)),
        "train_rows": train_shape[0],
        "test_rows": test_shape[0],
        "selected_original_features": len(SELECTED_FEATURES),
        "numerical_features": len(numerical_features),
        "categorical_features": len(categorical_features),
        "transformed_columns": train_shape[1],
        "default_rate": {
            "before_sampling": dataset_info["target_before_sampling"]["default_rate"],
            "after_sampling": dataset_info["target_after_sampling"]["default_rate"],
            "train": float(y_train.mean()),
            "test": float(y_test.mean()),
        },
        "stale_files_removed": removed,
        "output_dir": str(PROCESSED_DIR),
    }


# Rebuilds the raw (untransformed) training features in the same row order as X_train / y_train.
# Cross-validation refits the preprocessor inside every fold, so it needs the rows before transforming.
def load_training_features(
    processed_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Return (features, target, numerical, categorical) for the training applicants.

    Rows come from the saved applicant sample (application_train_<n>.csv),
    restricted to the 80 selected features, put through the same deterministic
    feature handling as preprocessing (DAYS_EMPLOYED placeholder) and ordered
    exactly like applicant_ids_train.npy. Nothing here is fitted.
    """
    directory = processed_dir or PROCESSED_DIR
    metadata = json.loads((directory / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    sample_file = (metadata.get("dataset") or {}).get("sample_file")
    if not sample_file or not (directory / sample_file).exists():
        raise FileNotFoundError(
            f"Applicant sample {sample_file!r} not found in {directory}. "
            "Re-run `python src/preprocessing.py`."
        )
    sample = select_features(pd.read_csv(directory / sample_file, low_memory=False))
    train_ids = np.load(directory / "applicant_ids_train.npy")
    indexed = sample.set_index("SK_ID_CURR", drop=False)
    missing = np.setdiff1d(train_ids, indexed.index.to_numpy())
    if missing.size:
        raise ValueError(f"{missing.size} training applicant IDs are not in {sample_file}")
    rows = indexed.loc[train_ids].reset_index(drop=True)
    features, target, _ = prepare_features(rows)
    if target is None:
        raise ValueError(f"{sample_file} has no TARGET column")
    numerical = list(metadata["numerical_features"])
    categorical = list(metadata["categorical_features"])
    return features[numerical + categorical], target, numerical, categorical


# Checks that preprocessing has finished and all its output files exist before later steps run.
# Returns the run ID (metadata timestamp), or raises an error that says how to fix the problem.
def completed_run_id(processed_dir: Path | None = None) -> str:
    """Return the ID of the finished preprocessing run whose files are in processed_dir.

    Training, evaluation and the analysis scripts call this first so they never
    read half-written matrices or label reports with the wrong run. The run ID is
    preprocessing_metadata.json's ``generated_at_utc``, which save_artifacts()
    writes after the matrices. Raises RuntimeError with the fix when preprocessing
    is still running, failed part-way, or has not been run.
    """
    directory = processed_dir or PROCESSED_DIR
    if (directory / IN_PROGRESS_MARKER).exists():
        raise RuntimeError(
            f"Preprocessing has not finished ({directory / IN_PROGRESS_MARKER} exists). "
            "Wait for `python src/preprocessing.py` to complete, or re-run it if it was interrupted."
        )
    missing = [name for name in REQUIRED_PROCESSED_FILES if not (directory / name).exists()]
    if missing:
        raise RuntimeError(
            f"Preprocessing outputs missing from {directory}: {', '.join(missing)}. "
            "Run `python src/preprocessing.py` first."
        )
    metadata = json.loads((directory / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    run_id = metadata.get("generated_at_utc")
    if not run_id:
        raise RuntimeError(
            "preprocessing_metadata.json has no generated_at_utc run ID. "
            "Re-run `python src/preprocessing.py`."
        )
    return str(run_id)


# Reads this script's command-line options (applicant count, plus --nrows for quick smoke tests).
# Returns the parsed options so the script can pass them to preprocess_application_data().
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Home Credit application data")
    parser.add_argument(
        "--applicants",
        type=int,
        default=N_APPLICANTS,
        help=f"Stratified applicant sample size (default {N_APPLICANTS:,})",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Smoke test only: read just the first N raw rows (use with a smaller --applicants)",
    )
    return parser.parse_args(argv)


# Command-line entry point: prints one summary line on success, the error and traceback on failure.
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    status = run_task(
        "preprocessing",
        preprocess_application_data,
        args.nrows,
        args.applicants,
        summarize=lambda summary: summary,
    )
    summary = status.get("summary", {})
    return report_status(
        status,
        f"Preprocessing completed: {summary.get('selected_rows', 0):,} of "
        f"{summary.get('original_rows', 0):,} applicants, {summary.get('selected_original_features', 0)} "
        f"original features -> {summary.get('transformed_columns', 0)} transformed columns; "
        f"train {summary.get('train_rows', 0):,} / test {summary.get('test_rows', 0):,}; "
        "metadata -> data/processed/preprocessing_metadata.json",
    )


if __name__ == "__main__":
    sys.exit(main())
