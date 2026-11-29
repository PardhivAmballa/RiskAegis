"""Shared test fixtures.

`synthetic_artifacts` builds TEST-ONLY artifacts in pytest's temporary directory:
synthetic rows that follow the project's 80 selected Home Credit input columns
(src/feature_selection.py), typed and given category levels from the committed
data/processed/preprocessing_metadata.json, passed through the
project's own prepare_features / build_preprocessor / build_baseline_models code
with tiny model sizes. They verify the inference and UI plumbing only; they are
never written to data/ or models/ and say nothing about real model quality.

Run from the repository root:  python -m pytest tests -q
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.feature_selection import SELECTED_FEATURES  # noqa: E402
from src.preprocessing import build_preprocessor, identify_feature_types, prepare_features  # noqa: E402
from src.train_models import build_baseline_models, fit_model  # noqa: E402

SYNTHETIC_ROWS = 3000
PCA_FIXTURE_MODELS = ("decision_tree", "xgboost")
HELDOUT_ROWS = 400


@dataclass(frozen=True)
class SyntheticArtifacts:
    processed: Path
    models: Path
    applicants_csv: Path
    labelled: pd.DataFrame


# Creates fake applicant rows with the 80 selected Home Credit input columns.
# Column types and category levels come from the committed metadata, which lists all 80 whether
# it was written by the 80-feature pipeline or an older run. Values are random, so results say
# nothing about real model quality.
def _synthetic_frame(rng: np.random.Generator) -> pd.DataFrame:
    meta = json.loads((REPO / "data/processed/preprocessing_metadata.json").read_text(encoding="utf-8"))
    selected = set(SELECTED_FEATURES)
    numerical = [c for c in meta["numerical_features"] if c in selected]
    categorical = [c for c in meta["categorical_features"] if c in selected]
    if set(numerical) | set(categorical) != selected:
        raise RuntimeError("Committed preprocessing metadata does not describe all 80 selected features")
    names = meta["transformed_feature_names"]

    n = SYNTHETIC_ROWS
    target = (rng.random(n) < 0.1).astype(int)
    columns: dict[str, object] = {"SK_ID_CURR": np.arange(100000, 100000 + n), "TARGET": target}
    for column in numerical:
        values = rng.normal(0, 1, n)
        if column.startswith("EXT_SOURCE"):
            values = rng.random(n) - 0.3 * target * rng.random(n)
        elif column == "DAYS_EMPLOYED":
            values = -rng.integers(0, 15000, n).astype(float)
            values[rng.random(n) < 0.18] = 365243
        elif column == "DAYS_BIRTH":
            values = -rng.integers(7000, 25000, n).astype(float)
        values = values.astype(float)
        values[rng.random(n) < 0.1] = np.nan
        columns[column] = values
    for column in categorical:
        prefix = f"categorical__{column}_"
        levels = [x[len(prefix):] for x in names if x.startswith(prefix) and x[len(prefix):] != "__MISSING__"]
        values = rng.choice(levels, n).astype(object)
        values[rng.random(n) < 0.1] = np.nan
        columns[column] = values
    return pd.DataFrame(columns)


# Builds a small test-only preprocessor, models and data files in a temporary folder.
# Shared by all tests in one session, so the slow setup runs only once.
@pytest.fixture(scope="session")
def synthetic_artifacts(tmp_path_factory: pytest.TempPathFactory) -> SyntheticArtifacts:
    root = tmp_path_factory.mktemp("synthetic_artifacts")
    processed, models = root / "processed", root / "models"
    processed.mkdir()
    models.mkdir()

    labelled = _synthetic_frame(np.random.default_rng(0))
    features, target, _ = prepare_features(labelled)
    numerical, categorical = identify_feature_types(features)
    preprocessor = build_preprocessor(numerical, categorical)
    X = sparse.csr_matrix(preprocessor.fit_transform(features))
    joblib.dump(preprocessor, processed / "preprocessor.joblib")

    y = target.to_numpy()
    for name, model in build_baseline_models(y).items():
        if "n_estimators" in model.get_params():
            model.set_params(n_estimators=10)
        fit_model(model, name, X, y)
        joblib.dump(model, models / f"{name}.joblib")

    pca = PCA(n_components=50, svd_solver="randomized", random_state=42).fit(X.toarray())
    joblib.dump(pca, models / "pca.joblib")
    X_pca = pca.transform(X.toarray())
    for name in PCA_FIXTURE_MODELS:
        model = build_baseline_models(y)[name]
        if "n_estimators" in model.get_params():
            model.set_params(n_estimators=10)
        fit_model(model, name, X_pca, y)
        joblib.dump(model, models / f"{name}_pca.joblib")

    # Held-out test + training files in the layout written by preprocessing.py / train_models.py.
    sparse.save_npz(processed / "X_test.npz", X[:HELDOUT_ROWS])
    np.save(processed / "y_test.npy", y[:HELDOUT_ROWS].astype("int8"))
    np.save(processed / "X_test_pca.npy", X_pca[:HELDOUT_ROWS])

    # Train split (remaining rows, for ablation test)
    sparse.save_npz(processed / "X_train.npz", X[HELDOUT_ROWS:])
    np.save(processed / "y_train.npy", y[HELDOUT_ROWS:].astype("int8"))

    applicants_csv = root / "applicants.csv"
    labelled.drop(columns=["TARGET"]).head(200).to_csv(applicants_csv, index=False)
    return SyntheticArtifacts(processed, models, applicants_csv, labelled.head(200).reset_index(drop=True))
