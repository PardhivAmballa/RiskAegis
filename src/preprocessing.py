"""Home Credit preprocessing.

Inputs: application_train.csv. Outputs: CSR matrices, NumPy targets/IDs,
the fitted ColumnTransformer, and JSON metadata under data/processed/.
The preprocessing transform is fitted only on the 70% training split; the
validation and test splits are transformed without refitting.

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "application_train.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42
EMPLOYMENT_PLACEHOLDER = 365243
# Exists only while preprocess_application_data() is running (gitignored with data/processed/*).
IN_PROGRESS_MARKER = ".preprocessing_in_progress"
# Files every later step (training, evaluation, analysis) reads from data/processed/.
REQUIRED_PROCESSED_FILES = (
    "X_train.npz", "X_val.npz", "X_test.npz",
    "y_train.npy", "y_val.npy", "y_test.npy",
    "preprocessor.joblib", "feature_metadata.json", "preprocessing_metadata.json",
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


# Saves the train/validation/test matrices, labels, IDs and fitted preprocessor to data/processed/.
# Also writes the metadata JSON files (sizes, feature names, run ID) used by later steps and the UI.
def save_artifacts(
    preprocessor: ColumnTransformer,
    X_train: sparse.spmatrix,
    X_val: sparse.spmatrix,
    X_test: sparse.spmatrix,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    applicant_ids_train: pd.Series,
    applicant_ids_val: pd.Series,
    applicant_ids_test: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
    feature_names: list[str],
) -> None:
    """Persist reusable outputs.

    X_train/X_val/X_test are CSR float matrices; y and applicant arrays are
    1-D NumPy arrays; preprocessor.joblib is fitted only on training data.

    Validation split (X_val / y_val) is used for threshold selection in
    evaluate.py.  It is **never** used to fit any model or preprocessor step.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(PROCESSED_DIR / "X_train.npz", sparse.csr_matrix(X_train))
    sparse.save_npz(PROCESSED_DIR / "X_val.npz", sparse.csr_matrix(X_val))
    sparse.save_npz(PROCESSED_DIR / "X_test.npz", sparse.csr_matrix(X_test))
    np.save(PROCESSED_DIR / "y_train.npy", y_train.to_numpy())
    np.save(PROCESSED_DIR / "y_val.npy", y_val.to_numpy())
    np.save(PROCESSED_DIR / "y_test.npy", y_test.to_numpy())
    np.save(PROCESSED_DIR / "applicant_ids_train.npy", applicant_ids_train.to_numpy())
    np.save(PROCESSED_DIR / "applicant_ids_val.npy", applicant_ids_val.to_numpy())
    np.save(PROCESSED_DIR / "applicant_ids_test.npy", applicant_ids_test.to_numpy())
    joblib.dump(preprocessor, PROCESSED_DIR / "preprocessor.joblib")

    n_transformed = int(X_train.shape[1])
    run_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
    }

    metadata = {
        **run_metadata,
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "val_size": 0.10,
        "val_note": (
            "Validation split carved from training rows after test split. "
            "Used for threshold selection in evaluate.py; never for fitting."
        ),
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
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "transformed_feature_names": feature_names,
        "train_rows": int(X_train.shape[0]),
        "val_rows": int(X_val.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "transformed_columns": n_transformed,
    }
    with (PROCESSED_DIR / "preprocessing_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2)

    feature_metadata = {
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "feature_names": feature_names,
        "excluded_features": ["SK_ID_CURR", "TARGET"],
    }
    with (PROCESSED_DIR / "feature_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(feature_metadata, handle, indent=2)

    # Keep artifact_manifest in sync with actual shapes.
    manifest = {
        "X_train.npz": f"scipy CSR sparse matrix; shape ({X_train.shape[0]}, {n_transformed})",
        "X_val.npz": f"scipy CSR sparse matrix; shape ({X_val.shape[0]}, {n_transformed})",
        "X_test.npz": f"scipy CSR sparse matrix; shape ({X_test.shape[0]}, {n_transformed})",
        "X_train_pca.npy": f"NumPy float array; shape ({X_train.shape[0]}, 50) — written by train_models.py",
        "X_val_pca.npy": f"NumPy float array; shape ({X_val.shape[0]}, 50) — written by train_models.py",
        "X_test_pca.npy": f"NumPy float array; shape ({X_test.shape[0]}, 50) — written by train_models.py",
        "y_train.npy": f"NumPy int8 target; shape ({X_train.shape[0]},)",
        "y_val.npy": f"NumPy int8 target; shape ({X_val.shape[0]},)",
        "y_test.npy": f"NumPy int8 target; shape ({X_test.shape[0]},)",
        "applicant_ids_train.npy": f"NumPy SK_ID_CURR array; shape ({X_train.shape[0]},)",
        "applicant_ids_val.npy": f"NumPy SK_ID_CURR array; shape ({X_val.shape[0]},)",
        "applicant_ids_test.npy": f"NumPy SK_ID_CURR array; shape ({X_test.shape[0]},)",
        "preprocessor.joblib": "fitted sklearn ColumnTransformer; training data only",
        "preprocessing_metadata.json": "split, target, placeholder, and feature metadata",
        "feature_metadata.json": "numerical/categorical names and excluded identifiers",
        "leakage_guard": "SK_ID_CURR and TARGET excluded from model inputs",
    }
    with (PROCESSED_DIR / "artifact_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


# Runs the whole preprocessing step: load, split 70/10/20, fit on train, transform and save.
# Marks the run as 'in progress' until every file is saved; returns a summary of the split sizes.
def preprocess_application_data(
    nrows: int | None = None,
) -> dict[str, object]:
    """Run Home Credit preprocessing and persist all reusable outputs.

    Split strategy (leakage-safe)
    -----------------------------
    1. Stratified 80/20 train+val / test split.
    2. The 80% portion is further split 10% (of original) to form a validation
       set.  Final proportions: ~70% train, ~10% val, ~20% test.
    3. The preprocessor (imputers + scaler + encoder) is fitted on training
       rows only and then applied to val and test without refitting.
    4. The validation split is saved as X_val / y_val for threshold selection
       in evaluate.py; it is never used for model fitting.

    While this runs, data/processed/.preprocessing_in_progress exists, so
    training, evaluation and analysis refuse to start (see completed_run_id).
    It is removed only after every artifact and the metadata have been saved.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    marker = PROCESSED_DIR / IN_PROGRESS_MARKER
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")

    data = load_application_data(nrows=nrows)
    features, target, applicant_ids = prepare_features(data)
    numerical_features, categorical_features = identify_feature_types(features)

    # --- Step 1: carve out final held-out test set (20%) ---
    (
        features_trainval,
        features_test,
        y_trainval,
        y_test,
        ids_trainval,
        ids_test,
    ) = train_test_split(
        features,
        target,
        applicant_ids,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    # --- Step 2: split remaining 80% into train (87.5% of 80% ≈ 70%) and val ---
    # val_size relative to trainval such that val ≈ 10% of full dataset.
    val_fraction_of_trainval = 0.10 / 0.80  # ≈ 0.125
    (
        features_train,
        features_val,
        y_train,
        y_val,
        ids_train,
        ids_val,
    ) = train_test_split(
        features_trainval,
        y_trainval,
        ids_trainval,
        test_size=val_fraction_of_trainval,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )

    # --- Step 3: fit preprocessor on training rows only ---
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    X_train = preprocessor.fit_transform(features_train)
    X_val = preprocessor.transform(features_val)
    X_test = preprocessor.transform(features_test)

    X_train = sparse.csr_matrix(X_train)
    X_val = sparse.csr_matrix(X_val)
    X_test = sparse.csr_matrix(X_test)

    train_shape = X_train.shape
    val_shape = X_val.shape
    test_shape = X_test.shape
    if train_shape is None or val_shape is None or test_shape is None:
        raise ValueError("Preprocessed matrices must have defined shapes")

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except AttributeError:
        feature_names = [f"{index}" for index in range(train_shape[1])]

    save_artifacts(
        preprocessor,
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        ids_train,
        ids_val,
        ids_test,
        numerical_features,
        categorical_features,
        feature_names,
    )
    # All outputs are written: later pipeline steps may now use this run.
    marker.unlink(missing_ok=True)

    return {
        "train_rows": train_shape[0],
        "val_rows": val_shape[0],
        "test_rows": test_shape[0],
        "transformed_columns": train_shape[1],
        "numerical_features": len(numerical_features),
        "categorical_features": len(categorical_features),
        "train_target_counts": y_train.value_counts().sort_index().to_dict(),
        "val_target_counts": y_val.value_counts().sort_index().to_dict(),
        "test_target_counts": y_test.value_counts().sort_index().to_dict(),
        "output_dir": str(PROCESSED_DIR),
    }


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


# Reads this script's command-line options (an optional --sample-size for quick test runs).
# Returns the parsed options so the script can pass them to preprocess_application_data().
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess Home Credit application data")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional row count for a smoke test",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(preprocess_application_data(args.sample_size), indent=2))
