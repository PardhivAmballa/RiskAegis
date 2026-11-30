"""Inference for saved RiskAegis models.

Loads the training-fitted preprocessor (data/processed/preprocessor.joblib),
the baseline models (models/<name>.joblib) and, when available, the PCA
transform (models/pca.joblib) with its PCA models (models/<name>_pca.joblib).

Nothing is trained or refitted here. Raw applicant rows (application_train /
application_test column names; TARGET not required) pass through the same
deterministic feature handling used in training (preprocessing.apply_feature_handling)
and then the saved ColumnTransformer, so missing fields are imputed exactly as
during training (training medians + missing indicators, "__MISSING__" category).

Scores are predict_proba(class 1) of class-weighted models. They rank risk but
are NOT calibrated default probabilities. The classification flags a row when its
score is >= the model's cross-validation-selected threshold (from
reports/evaluation_metadata.json), i.e. the same decision rule as
reports/model_comparison.csv; 0.5 is used only if that file is unavailable.

CLI: python src/predict.py --input applicants.csv --model xgboost --output scored.csv
"""

from __future__ import annotations

import argparse
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

try:
    from src.preprocessing import (
        EMPLOYMENT_PLACEHOLDER,
        PROCESSED_DIR,
        apply_feature_handling,
    )
    from src.thresholds import DEFAULT_THRESHOLD, apply_threshold, thresholds_or_default
    from src.train_models import AVAILABLE_MODELS, MODELS_DIR, transform_in_batches
except ModuleNotFoundError as exc:  # executed as `python src/predict.py`
    if exc.name != "src":
        raise
    from preprocessing import (  # type: ignore[no-redef]
        EMPLOYMENT_PLACEHOLDER,
        PROCESSED_DIR,
        apply_feature_handling,
    )
    from thresholds import DEFAULT_THRESHOLD, apply_threshold, thresholds_or_default  # type: ignore[no-redef]
    from train_models import AVAILABLE_MODELS, MODELS_DIR, transform_in_batches  # type: ignore[no-redef]


ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
PLACEHOLDER_INDICATOR = "DAYS_EMPLOYED_IS_PLACEHOLDER"
MISSING_CATEGORY = "__MISSING__"
PREPROCESSOR_FILE = "preprocessor.joblib"
PCA_FILE = "pca.joblib"

MODEL_DISPLAY_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
}
RISK_LABELS = {1: "High risk (flagged)", 0: "Lower risk (not flagged)"}

__all__ = [
    "ArtifactError",
    "InputValidationError",
    "ModelSpec",
    "PredictionResult",
    "RiskPredictor",
    "ValidationReport",
    "EMPLOYMENT_PLACEHOLDER",
    "ID_COLUMN",
    "TARGET_COLUMN",
    "model_display_name",
]


class ArtifactError(RuntimeError):
    """A required saved artifact is missing or inconsistent."""


class InputValidationError(ValueError):
    """Applicant input cannot be scored."""


# Turns a model key like 'xgboost_pca' into a readable name like 'XGBoost (PCA-50)'.
# Used for model labels everywhere in the UI and in prediction outputs.
def model_display_name(key: str) -> str:
    """Human-readable name for a model key such as 'xgboost_pca'."""
    base = key[:-4] if key.endswith("_pca") else key
    name = MODEL_DISPLAY_NAMES.get(base, base.replace("_", " ").title())
    return f"{name} (PCA-50)" if key.endswith("_pca") else name


@dataclass(frozen=True)
class ModelSpec:
    key: str
    base_name: str
    uses_pca: bool
    path: Path

    # Returns the readable display name of this model.
    # Lets the UI show 'Random Forest' instead of the file key 'random_forest'.
    @property
    def label(self) -> str:
        return model_display_name(self.key)


@dataclass
class ValidationReport:
    n_rows: int
    recognized_columns: list[str]
    missing_columns: list[str]
    ignored_columns: list[str]
    dropped_columns: list[str]
    row_errors: dict[int, list[str]] = field(default_factory=dict)
    unseen_categories: dict[str, list[str]] = field(default_factory=dict)

    # Lists the row positions that passed validation and can be scored.
    # Rows with any recorded error are left out.
    @property
    def valid_positions(self) -> list[int]:
        return [i for i in range(self.n_rows) if i not in self.row_errors]

    # Returns how many rows passed validation.
    # Shown as 'Valid rows' on the Batch Prediction page.
    @property
    def n_valid(self) -> int:
        return self.n_rows - len(self.row_errors)


@dataclass
class PredictionResult:
    table: pd.DataFrame
    report: ValidationReport
    model: ModelSpec


# Loads a saved .joblib file and records any warnings, such as a library version mismatch.
# Turns loading failures into ArtifactError so the UI shows a clear message instead of crashing.
def _load_joblib(path: Path) -> tuple[Any, list[str]]:
    """joblib.load while recording (not hiding) deserialization warnings.

    Unpickling failures (typically a scikit-learn/XGBoost version mismatch with the
    environment that saved the artifact) are re-raised as ArtifactError.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            obj = joblib.load(path)
        except Exception as exc:
            raise ArtifactError(
                f"Could not load {path.name} ({type(exc).__name__}: {exc}). This usually means the "
                "installed scikit-learn/XGBoost versions differ from those that saved the artifact."
            ) from exc
    messages = sorted({f"{path.name}: {w.category.__name__}: {w.message}" for w in caught})
    return obj, messages


# Finds which predict_proba column belongs to class 1 (payment difficulty).
# Raises ArtifactError if a model was trained without class 1.
def _positive_column(model: Any) -> int:
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ArtifactError(f"Model classes {classes} do not include the positive class 1")
    return classes.index(1)


class RiskPredictor:
    """Scores raw applicant records with the saved preprocessing and models."""

    # Loads the saved preprocessor and reads the expected columns, categories and training medians.
    # Raises ArtifactError if preprocessor.joblib is missing or is not the expected kind of object.
    def __init__(self, processed_dir: Path = PROCESSED_DIR, models_dir: Path = MODELS_DIR):
        self.processed_dir = Path(processed_dir)
        self.models_dir = Path(models_dir)
        self.load_warnings: list[str] = []
        self._models: dict[str, Any] = {}
        self._pca: Any = None
        self._lock = threading.Lock()
        # Thresholds saved by evaluate.py next to models/ (i.e. <project>/reports/).
        self.thresholds: dict[str, float] = thresholds_or_default(self.models_dir.parent / "reports")

        preprocessor_path = self.processed_dir / PREPROCESSOR_FILE
        if not preprocessor_path.exists():
            raise ArtifactError(
                f"Fitted preprocessor not found: {preprocessor_path}. "
                "Run `python src/preprocessing.py` (see README) to create it."
            )
        self.preprocessor, messages = _load_joblib(preprocessor_path)
        self.load_warnings.extend(messages)

        if not hasattr(self.preprocessor, "feature_names_in_"):
            raise ArtifactError("Preprocessor was not fitted on a named DataFrame")
        self.feature_order: list[str] = [str(c) for c in self.preprocessor.feature_names_in_]

        self.numerical_features: list[str] = []
        self.categorical_features: list[str] = []
        for name, _, columns in self.preprocessor.transformers_:
            if name == "numerical":
                self.numerical_features = [str(c) for c in columns]
            elif name == "categorical":
                self.categorical_features = [str(c) for c in columns]
        if not self.numerical_features or not self.categorical_features:
            raise ArtifactError("Preprocessor lacks the expected numerical/categorical transformers")

        # Raw columns a user can supply; the placeholder flag is always derived.
        self.input_columns = [c for c in self.feature_order if c != PLACEHOLDER_INDICATOR]

        encoder = self.preprocessor.named_transformers_["categorical"].named_steps["encoder"]
        self.category_levels: dict[str, list[str]] = {
            column: [str(v) for v in levels if str(v) != MISSING_CATEGORY]
            for column, levels in zip(self.categorical_features, encoder.categories_)
        }
        imputer = self.preprocessor.named_transformers_["numerical"].named_steps["imputer"]
        self.numerical_medians: dict[str, float] = {
            column: float(value)
            for column, value in zip(self.numerical_features, imputer.statistics_)
        }
        self.n_transformed = len(self.preprocessor.get_feature_names_out())

    # ------------------------------------------------------------------ models

    # Lists the models whose .joblib files exist (PCA models also need pca.joblib).
    # Fills the model selector, so users can only pick models that can actually run.
    def available_models(self) -> list[ModelSpec]:
        """Models whose saved artifacts exist (PCA models also need pca.joblib)."""
        specs: list[ModelSpec] = []
        pca_ready = (self.models_dir / PCA_FILE).exists()
        for name in AVAILABLE_MODELS:
            path = self.models_dir / f"{name}.joblib"
            if path.exists():
                specs.append(ModelSpec(name, name, False, path))
        if pca_ready:
            for name in AVAILABLE_MODELS:
                path = self.models_dir / f"{name}_pca.joblib"
                if path.exists():
                    specs.append(ModelSpec(f"{name}_pca", name, True, path))
        return specs

    # Lists the expected model and PCA files that are missing from the models folder.
    # Shown in the UI to explain why some models cannot be used.
    def missing_artifacts(self) -> list[str]:
        expected = [f"{n}.joblib" for n in AVAILABLE_MODELS]
        expected += [PCA_FILE] + [f"{n}_pca.joblib" for n in AVAILABLE_MODELS]
        return [f for f in expected if not (self.models_dir / f).exists()]

    # Returns the details (file path, PCA or not) of one available model.
    # Raises ArtifactError if that model's files are not present.
    def get_spec(self, key: str) -> ModelSpec:
        for spec in self.available_models():
            if spec.key == key:
                return spec
        raise ArtifactError(f"Model '{key}' is not available in {self.models_dir}")

    # Loads a model once and keeps it in memory, after checking its feature count and class labels.
    # Later predictions reuse the loaded model instead of reading the file again.
    def load_model(self, key: str) -> Any:
        """Load (once) and sanity-check a saved model."""
        with self._lock:
            if key in self._models:
                return self._models[key]
            spec = self.get_spec(key)
            model, messages = _load_joblib(spec.path)
            self.load_warnings.extend(messages)
            if not hasattr(model, "predict_proba"):
                raise ArtifactError(f"{spec.path.name} has no predict_proba")
            expected = self._load_pca().n_components_ if spec.uses_pca else self.n_transformed
            if getattr(model, "n_features_in_", expected) != expected:
                raise ArtifactError(
                    f"{spec.path.name} expects {model.n_features_in_} features, "
                    f"but the saved pipeline produces {expected}"
                )
            _positive_column(model)
            self._models[key] = model
            return model

    # Loads pca.joblib once and checks it expects the same number of features as the preprocessor.
    # Needed to turn applicant rows into the 50 components used by the PCA models.
    def _load_pca(self) -> Any:
        if self._pca is None:
            path = self.models_dir / PCA_FILE
            if not path.exists():
                raise ArtifactError(f"PCA transform not found: {path}")
            pca, messages = _load_joblib(path)
            self.load_warnings.extend(messages)
            if pca.n_features_in_ != self.n_transformed:
                raise ArtifactError(
                    f"pca.joblib expects {pca.n_features_in_} features, "
                    f"but the preprocessor produces {self.n_transformed}"
                )
            self._pca = pca
        return self._pca

    # -------------------------------------------------------------- validation

    # Checks uploaded or typed applicant data: column names, numeric values and empty rows.
    # Returns features in training order plus a report of problems; bad rows are marked, not guessed.
    def validate(self, data: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
        """Check columns and types; return raw-schema features in training order.

        Absent feature columns become missing values (imputed by the saved
        preprocessor). Rows with non-numeric values in numeric columns, or with
        no feature values at all, are reported as invalid instead of guessed.
        """
        if not isinstance(data, pd.DataFrame):
            raise InputValidationError("Input must be a pandas DataFrame")
        frame = data.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        duplicated = sorted({c for c in frame.columns if list(frame.columns).count(c) > 1})
        if duplicated:
            raise InputValidationError(f"Duplicate column names: {duplicated}")
        if frame.empty:
            raise InputValidationError("Input contains no rows")
        frame = frame.reset_index(drop=True)

        known = set(self.input_columns)
        recognized = [c for c in self.input_columns if c in frame.columns]
        if not recognized:
            raise InputValidationError(
                "None of the columns match the training features "
                "(expected Home Credit application column names such as "
                "AMT_INCOME_TOTAL, AMT_CREDIT, EXT_SOURCE_2)."
            )
        dropped = [c for c in (TARGET_COLUMN, PLACEHOLDER_INDICATOR) if c in frame.columns]
        ignored = [
            c for c in frame.columns
            if c not in known and c not in {ID_COLUMN, TARGET_COLUMN, PLACEHOLDER_INDICATOR}
        ]
        missing = [c for c in self.input_columns if c not in frame.columns]

        n_rows = len(frame)
        row_errors: dict[int, list[str]] = {}
        unseen: dict[str, list[str]] = {}
        clean: dict[str, pd.Series] = {}

        for column in self.input_columns:
            if column not in frame.columns:
                dtype = object if column in self.categorical_features else float
                clean[column] = pd.Series([np.nan] * n_rows, dtype=dtype)
                continue
            raw = frame[column]
            if column in self.categorical_features:
                values = [
                    (str(v).strip() or np.nan) if not pd.isna(v) else np.nan
                    for v in raw.tolist()
                ]
                series = pd.Series(values, dtype=object)
                levels = set(self.category_levels.get(column, []))
                new = sorted({v for v in values if isinstance(v, str)} - levels)
                if new:
                    unseen[column] = new
                clean[column] = series
            else:
                if raw.dtype == object or pd.api.types.is_string_dtype(raw):
                    raw = raw.map(lambda v: np.nan if isinstance(v, str) and not v.strip() else v)
                numeric = pd.to_numeric(raw, errors="coerce").astype(float)
                infinite = np.isinf(numeric.to_numpy())
                numeric[infinite] = np.nan
                bad = (raw.notna().to_numpy() & numeric.isna().to_numpy())
                for position in np.flatnonzero(bad):
                    row_errors.setdefault(int(position), []).append(
                        f"{column}: invalid numeric value {raw.iloc[position]!r}"
                    )
                clean[column] = numeric

        features = pd.DataFrame(clean)
        provided = features[recognized].notna().any(axis=1).to_numpy()
        for position in np.flatnonzero(~provided):
            row_errors.setdefault(int(position), []).append("no feature values provided")

        features = apply_feature_handling(features)
        features = features[self.feature_order]
        features[self.categorical_features] = features[self.categorical_features].astype(object)

        report = ValidationReport(
            n_rows=n_rows,
            recognized_columns=recognized,
            missing_columns=missing,
            ignored_columns=ignored,
            dropped_columns=dropped,
            row_errors=row_errors,
            unseen_categories=unseen,
        )
        return features, report

    # Applies the saved, training-fitted preprocessor to validated applicant rows.
    # Returns the encoded sparse matrix and checks it is as wide as it was during training.
    def transform(self, features: pd.DataFrame) -> sparse.csr_matrix:
        """Apply the saved, training-fitted ColumnTransformer."""
        matrix = self.preprocessor.transform(features)
        matrix = sparse.csr_matrix(matrix)
        matrix_shape = matrix.shape
        if matrix_shape is None:
            raise ArtifactError("Preprocessor produced a matrix with no defined shape")
        if matrix_shape[1] != self.n_transformed:
            raise ArtifactError(
                f"Preprocessor produced {matrix_shape[1]} columns; expected {self.n_transformed}"
            )
        return matrix

    # -------------------------------------------------------------- prediction

    # Returns the score cut-off used to flag a row as high risk for this model.
    def threshold_for(self, model_key: str) -> float:
        return self.thresholds.get(model_key, DEFAULT_THRESHOLD)

    # Scores every valid row with the chosen model and gives a risk score and a high/low risk label.
    # Invalid rows stay in the output table with their reasons and no score.
    def predict(self, data: pd.DataFrame, model_key: str) -> PredictionResult:
        """Score every valid row; invalid rows are kept in the output with reasons."""
        spec = self.get_spec(model_key)
        model = self.load_model(model_key)
        features, report = self.validate(data)
        valid = report.valid_positions

        scores = np.full(report.n_rows, np.nan)
        labels = pd.Series([pd.NA] * report.n_rows, dtype="Int64")
        if valid:
            matrix = self.transform(features.iloc[valid])
            model_input = transform_in_batches(self._load_pca(), matrix) if spec.uses_pca else matrix
            scores[valid] = model.predict_proba(model_input)[:, _positive_column(model)]
            labels.iloc[valid] = apply_threshold(scores[valid], self.threshold_for(model_key))

        table = pd.DataFrame({"row": np.arange(1, report.n_rows + 1)})
        id_source = next((c for c in data.columns if str(c).strip() == ID_COLUMN), None)
        if id_source is not None:
            table[ID_COLUMN] = data[id_source].reset_index(drop=True)
        table["model"] = spec.label
        table["default_risk_score"] = scores
        table["predicted_class"] = labels
        table["risk_classification"] = [
            RISK_LABELS[int(v)] if not pd.isna(v) else "Not scored" for v in labels
        ]
        table["status"] = ["scored" if i not in report.row_errors else "invalid" for i in range(report.n_rows)]
        table["issues"] = ["; ".join(report.row_errors.get(i, [])) for i in range(report.n_rows)]
        return PredictionResult(table=table, report=report, model=spec)

    # Scores a single applicant given as a dictionary of field values.
    # A convenience wrapper around predict() used by the Single Applicant page.
    def predict_one(self, record: dict[str, Any], model_key: str) -> PredictionResult:
        return self.predict(pd.DataFrame([record]), model_key)

    # -------------------------------------------------------- held-out data

    # Checks whether the saved labelled test files needed for this model exist.
    # Returns (True, '') or (False, reason) so the UI can explain what is missing.
    def heldout_available(self, model_key: str) -> tuple[bool, str]:
        """Whether the saved labelled test split exists for this model's input space."""
        spec = self.get_spec(model_key)
        matrix = "X_test_pca.npy" if spec.uses_pca else "X_test.npz"
        missing = [f for f in (matrix, "y_test.npy") if not (self.processed_dir / f).exists()]
        if missing:
            return False, "Missing held-out files in data/processed/: " + ", ".join(missing)
        return True, ""

    # Scores the saved held-out test set with one model, exactly as evaluate.py does.
    # Returns the true labels and the scores used by the Risk Policy Simulator and the dashboard.
    def heldout_scores(self, model_key: str) -> tuple[np.ndarray, np.ndarray]:
        """(y_test, class-1 scores) of a saved model on the saved held-out split.

        Uses the exact matrices written by preprocessing.py / train_models.py, the
        same inputs as evaluate.py; nothing is refitted.
        """
        ok, reason = self.heldout_available(model_key)
        if not ok:
            raise ArtifactError(reason)
        spec = self.get_spec(model_key)
        model = self.load_model(model_key)
        y_test = np.load(self.processed_dir / "y_test.npy")
        if spec.uses_pca:
            matrix = np.load(self.processed_dir / "X_test_pca.npy")
        else:
            matrix = sparse.load_npz(self.processed_dir / "X_test.npz").tocsr()
        if matrix.shape[0] != y_test.shape[0]:
            raise ArtifactError("Held-out matrix and y_test.npy have different row counts")
        if matrix.shape[1] != getattr(model, "n_features_in_", matrix.shape[1]):
            raise ArtifactError(f"{spec.path.name} does not match the saved held-out matrix width")
        scores = model.predict_proba(matrix)[:, _positive_column(model)]
        return y_test.astype(int), scores


# Command-line entry point: scores a CSV of applicants and prints or saves the predictions.
# Example: python src/predict.py --input applicants.csv --model xgboost --output scored.csv
def main() -> None:
    parser = argparse.ArgumentParser(description="Score applicants with a saved RiskAegis model")
    parser.add_argument("--input", required=True, type=Path, help="CSV of raw applicant rows")
    parser.add_argument("--model", default="xgboost", help="Model key, e.g. xgboost or xgboost_pca")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV")
    args = parser.parse_args()

    try:
        predictor = RiskPredictor()
        result = predictor.predict(pd.read_csv(args.input, low_memory=False), args.model)
    except (ArtifactError, InputValidationError) as exc:
        raise SystemExit(f"error: {exc}") from None
    for message in predictor.load_warnings:
        print(f"WARNING {message}")
    print(
        f"Scored {result.report.n_valid}/{result.report.n_rows} rows with {result.model.label}; "
        f"{len(result.report.missing_columns)} feature columns absent (imputed)."
    )
    if args.output:
        result.table.to_csv(args.output, index=False)
        print(f"Saved predictions to {args.output}")
    else:
        print(result.table.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
