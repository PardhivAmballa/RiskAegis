"""Focused tests for the 200k stratified sample, the 80-feature selection, the 80/20 split
and cross-validated threshold scores. All run on synthetic data in a temporary folder."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src import evaluate, feature_selection, preprocessing, train_models


# ------------------------------------------------------------ feature selection

# Checks the fixed list keeps exactly 80 of 120 features, excludes 40, and never includes ID/TARGET.
def test_selection_is_80_of_120_with_reasons():
    selected = feature_selection.SELECTED_FEATURES
    excluded = feature_selection.EXCLUDED_FEATURES
    assert len(selected) == len(set(selected)) == 80
    assert len(excluded) == 40
    assert not set(selected) & set(excluded)
    assert not set(selected) & {"SK_ID_CURR", "TARGET"}
    assert all(reason.strip() for reason in excluded.values())
    grouped = [f for _, features in feature_selection.SELECTION_GROUPS.values() for f in features]
    assert sorted(grouped) == sorted(selected)
    assert all(reason.strip() for reason, _ in feature_selection.SELECTION_GROUPS.values())


# Checks a missing selected feature, or an unexplained extra column, is rejected.
def test_validate_selection_rejects_missing_or_unaccounted_columns():
    columns = ["SK_ID_CURR", "TARGET", *feature_selection.SELECTED_FEATURES]
    feature_selection.validate_selection(columns)  # 80 selected only: fine
    with pytest.raises(ValueError, match="missing from the data"):
        feature_selection.validate_selection(columns[:-1])
    with pytest.raises(ValueError, match="neither selected nor excluded"):
        feature_selection.validate_selection([*columns, "SOMETHING_NEW"])


# Checks select_features returns ID, TARGET and the 80 features in the fixed order.
def test_select_features_keeps_id_target_and_80_columns(synthetic_artifacts):
    selected = feature_selection.select_features(synthetic_artifacts.labelled)
    assert list(selected.columns) == ["SK_ID_CURR", "TARGET", *feature_selection.SELECTED_FEATURES]


# ------------------------------------------------------------ sampling

# Checks the sample has the exact size, unique IDs, the same rate, and is identical on re-run.
def test_stratified_sample_is_exact_unique_reproducible_and_stratified():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({
        "SK_ID_CURR": np.arange(10_000),
        "TARGET": (rng.random(10_000) < 0.08).astype(int),
    })
    first = preprocessing.stratified_sample(data, 6_000)
    second = preprocessing.stratified_sample(data, 6_000)
    assert len(first) == 6_000
    assert first["SK_ID_CURR"].is_unique
    assert first["SK_ID_CURR"].tolist() == second["SK_ID_CURR"].tolist()
    assert first["SK_ID_CURR"].tolist() != data["SK_ID_CURR"].head(6_000).tolist()  # not the first rows
    assert abs(first["TARGET"].mean() - data["TARGET"].mean()) < 0.001
    with pytest.raises(ValueError, match="Cannot sample"):
        preprocessing.stratified_sample(data, 10_001)


# ------------------------------------------------------------ end-to-end preprocessing

# Runs real preprocessing on synthetic rows and checks sizes, overlap, finiteness and metadata.
def test_preprocessing_samples_selects_and_splits_80_20(synthetic_artifacts, tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "application_train.csv"
    raw.parent.mkdir()
    synthetic_artifacts.labelled.to_csv(raw, index=False)
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "X_val.npz").write_bytes(b"stale")  # left over from an older 70/10/20 run
    monkeypatch.setattr(preprocessing, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(preprocessing, "PROCESSED_DIR", processed)

    summary = preprocessing.preprocess_application_data(n_applicants=150)

    assert summary["selected_rows"] == 150
    assert (summary["train_rows"], summary["test_rows"]) == (120, 30)
    assert summary["selected_original_features"] == 80
    assert summary["stale_files_removed"] == ["X_val.npz"]
    assert not (processed / "X_val.npz").exists()

    sample = pd.read_csv(processed / "application_train_150.csv")
    assert len(sample) == 150 and sample["SK_ID_CURR"].is_unique

    ids_train = np.load(processed / "applicant_ids_train.npy")
    ids_test = np.load(processed / "applicant_ids_test.npy")
    assert not set(ids_train) & set(ids_test)
    X_train = sparse.load_npz(processed / "X_train.npz")
    X_test = sparse.load_npz(processed / "X_test.npz")
    assert X_train.shape[1] == X_test.shape[1]
    assert np.isfinite(X_train.data).all() and np.isfinite(X_test.data).all()

    metadata = json.loads((processed / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    assert metadata["selected_feature_count"] == 80
    assert metadata["split"]["train_test_id_overlap"] == 0
    assert metadata["dataset"]["selected_rows"] == 150
    assert metadata["transformed_columns"] == X_train.shape[1] == len(metadata["transformed_feature_names"])
    raw_inputs = [c for c in metadata["numerical_features"] + metadata["categorical_features"]
                  if c != "DAYS_EMPLOYED_IS_PLACEHOLDER"]
    assert sorted(raw_inputs) == sorted(feature_selection.SELECTED_FEATURES)
    assert "SK_ID_CURR" not in raw_inputs and "TARGET" not in raw_inputs

    selection = json.loads((processed / "selected_features.json").read_text(encoding="utf-8"))
    assert selection["selected_features"] == list(feature_selection.SELECTED_FEATURES)
    assert len(selection["excluded_features"]) == 40


# ------------------------------------------------------------ cross-validated thresholds

# Raw (untransformed) synthetic training rows plus their labels and column types.
def _raw_training_rows(synthetic_artifacts):
    selected = feature_selection.select_features(synthetic_artifacts.labelled)
    features, target, _ = preprocessing.prepare_features(selected)
    numerical, categorical = preprocessing.identify_feature_types(features)
    return features, target.to_numpy(), numerical, categorical


# Checks every training row gets exactly one out-of-fold score in [0, 1], for baseline and PCA.
def test_cross_validated_scores_cover_every_training_row(synthetic_artifacts):
    features, y, numerical, categorical = _raw_training_rows(synthetic_artifacts)
    scores = train_models.cross_validated_scores(
        features, y, numerical, categorical, ["decision_tree"], folds=3
    )
    assert set(scores) == {"decision_tree", "decision_tree_pca"}
    for values in scores.values():
        assert values.shape == (len(y),)
        assert np.all((values >= 0) & (values <= 1))


# Checks no fold's preprocessor or PCA is ever fitted on that fold's held-out rows.
def test_cross_validation_refits_preprocessing_and_pca_without_fold_leakage(synthetic_artifacts, monkeypatch):
    from sklearn.model_selection import StratifiedKFold

    features, y, numerical, categorical = _raw_training_rows(synthetic_artifacts)
    preprocessor_rows: list[set[int]] = []
    pca_rows: list[int] = []
    real_build, real_pca = train_models.build_preprocessor, train_models._fit_pca

    def spy_build(num, cat):
        preprocessor = real_build(num, cat)
        original = preprocessor.fit_transform

        def fit_transform(X, y=None):
            preprocessor_rows.append(set(X.index))
            return original(X, y)

        preprocessor.fit_transform = fit_transform
        return preprocessor

    def spy_pca(X, n_components=50):
        pca_rows.append(X.shape[0])
        return real_pca(X, n_components)

    monkeypatch.setattr(train_models, "build_preprocessor", spy_build)
    monkeypatch.setattr(train_models, "_fit_pca", spy_pca)
    train_models.cross_validated_scores(features, y, numerical, categorical, ["decision_tree"], folds=3)

    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    assert len(preprocessor_rows) == len(pca_rows) == 3  # a fresh fit in every fold
    for (fit_rows, held_out_rows), fitted_on, pca_fit_size in zip(folds, preprocessor_rows, pca_rows):
        assert fitted_on == set(features.index[fit_rows])
        assert not fitted_on & set(features.index[held_out_rows])
        assert pca_fit_size == len(fit_rows)


# Checks the raw training rows rebuilt for CV line up with y_train and the saved training IDs.
def test_load_training_features_matches_saved_training_split(synthetic_artifacts, tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "application_train.csv"
    raw.parent.mkdir()
    synthetic_artifacts.labelled.to_csv(raw, index=False)
    processed = tmp_path / "processed"
    monkeypatch.setattr(preprocessing, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(preprocessing, "PROCESSED_DIR", processed)
    preprocessing.preprocess_application_data(n_applicants=150)

    features, target, numerical, categorical = preprocessing.load_training_features(processed)
    assert len(features) == 120
    assert np.array_equal(target.to_numpy(), np.load(processed / "y_train.npy"))
    assert list(features.columns) == numerical + categorical
    # Refitting the saved recipe on these rows reproduces the saved training matrix exactly.
    rebuilt = preprocessing.build_preprocessor(numerical, categorical).fit_transform(features)
    saved = sparse.load_npz(processed / "X_train.npz")
    assert abs(sparse.csr_matrix(rebuilt) - saved).max() < 1e-9


# Checks evaluation refuses out-of-fold scores that do not match the training split size.
def test_evaluation_rejects_oof_scores_of_the_wrong_length(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "MODELS_DIR", tmp_path)
    (tmp_path / "oof_scores").mkdir()
    np.save(tmp_path / "oof_scores" / "xgboost.npy", np.zeros(10))
    assert evaluate._oof_scores("decision_tree", 10) is None  # CV skipped: falls back to 0.5
    assert evaluate._oof_scores("xgboost", 10).shape == (10,)
    with pytest.raises(ValueError, match="re-run train_models.py"):
        evaluate._oof_scores("xgboost", 12)
