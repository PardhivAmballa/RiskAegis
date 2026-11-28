"""Focused tests for safe reuse of shared PCA artifacts."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pytest
from scipy import sparse
from sklearn.decomposition import PCA

from src import train_models


# Checks a partial --models run refuses to overwrite PCA files built from different data.
# Every PCA file must be byte-for-byte unchanged after the refused run.
def test_partial_run_does_not_overwrite_unrelated_pca_artifacts(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    models = tmp_path / "models"
    processed.mkdir()
    models.mkdir()
    monkeypatch.setattr(train_models, "PROCESSED_DIR", processed)
    monkeypatch.setattr(train_models, "MODELS_DIR", models)

    X_train = sparse.csr_matrix(
        np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    )
    sparse.save_npz(processed / "X_val.npz", X_train[:2])
    sparse.save_npz(processed / "X_test.npz", X_train[2:])
    pca = PCA(n_components=1, random_state=42).fit(X_train.toarray())
    joblib.dump(pca, models / "pca.joblib")
    np.save(processed / "X_train_pca.npy", pca.transform(X_train.toarray()))
    np.save(processed / "X_val_pca.npy", pca.transform(X_train[:2].toarray()))
    np.save(processed / "X_test_pca.npy", pca.transform(X_train[2:].toarray()))
    metadata = models / "pca_training_metadata.json"
    metadata.write_text(json.dumps({"training_matrix_sha256": "unrelated"}), encoding="utf-8")

    paths = [
        models / "pca.joblib",
        processed / "X_train_pca.npy",
        processed / "X_val_pca.npy",
        processed / "X_test_pca.npy",
        metadata,
    ]
    before = {path: path.read_bytes() for path in paths}
    with pytest.raises(RuntimeError, match="partial --models run will not overwrite"):
        train_models._ensure_pca_artefacts(
            X_train,
            training_signature=train_models._training_matrix_signature(X_train),
            allow_refit=False,
        )
    assert {path: path.read_bytes() for path in paths} == before
