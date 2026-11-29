"""Reports may only be generated after preprocessing has finished, from models of the same run."""

import json
import re

import pandas as pd
import pytest

from src import evaluate, preprocessing, train_models
from src.preprocessing import IN_PROGRESS_MARKER, REQUIRED_PROCESSED_FILES, completed_run_id
from src.train_models import require_models_from_run

RUN = "2026-01-01T00:00:00+00:00"
OLD_RUN = "2025-12-01T00:00:00+00:00"
ALL_MODELS = [*train_models.AVAILABLE_MODELS, *(f"{m}_pca" for m in train_models.AVAILABLE_MODELS)]


# Builds a data/processed folder that looks like a finished preprocessing run.
# Files are empty placeholders because these checks only look at names and metadata.
def _finished_processed_dir(directory, run_id=RUN):
    directory.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_PROCESSED_FILES:
        (directory / name).write_text("", encoding="utf-8")
    (directory / "preprocessing_metadata.json").write_text(
        json.dumps({"generated_at_utc": run_id}), encoding="utf-8")
    return directory


# Builds a models folder whose metadata says every model came from preprocessing run `run_id`.
# Model files are empty placeholders; require_models_from_run only checks that they exist.
def _models_dir(directory, run_id=RUN):
    directory.mkdir(parents=True, exist_ok=True)
    for name in [*ALL_MODELS, "pca"]:
        (directory / f"{name}.joblib").write_text("", encoding="utf-8")
    entries = {m: {"preprocessing_run_id": run_id} for m in train_models.AVAILABLE_MODELS}
    (directory / "training_metadata.json").write_text(
        json.dumps({"pipeline_run_id": run_id, "models": entries}), encoding="utf-8")
    (directory / "pca_training_metadata.json").write_text(
        json.dumps({"pipeline_run_id": run_id, "models": entries}), encoding="utf-8")
    return directory


# Checks a finished preprocessing folder returns its metadata run ID.
# This ID is what reports use to record which data they came from.
def test_completed_run_id_returns_run_of_finished_preprocessing(tmp_path):
    assert completed_run_id(_finished_processed_dir(tmp_path)) == RUN


# Checks later steps are blocked while the 'in progress' marker file exists.
# Prevents reports from being made from half-written preprocessing output.
def test_completed_run_id_refuses_while_preprocessing_runs(tmp_path):
    processed = _finished_processed_dir(tmp_path)
    (processed / IN_PROGRESS_MARKER).write_text("started", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Preprocessing has not finished"):
        completed_run_id(processed)


# Checks later steps are blocked when a preprocessing output file is missing.
# The error must name the missing file.
def test_completed_run_id_refuses_missing_outputs(tmp_path):
    processed = _finished_processed_dir(tmp_path)
    (processed / "X_test.npz").unlink()
    with pytest.raises(RuntimeError, match="X_test.npz"):
        completed_run_id(processed)


# Checks the marker stays after a failed save and is removed after a successful run.
# Runs real preprocessing on synthetic rows inside a temporary folder.
def test_preprocessing_marks_run_complete_only_at_the_end(synthetic_artifacts, tmp_path, monkeypatch):
    raw = tmp_path / "application_train.csv"
    synthetic_artifacts.labelled.to_csv(raw, index=False)
    processed = tmp_path / "processed"
    monkeypatch.setattr(preprocessing, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(preprocessing, "PROCESSED_DIR", processed)

    # A crash while saving leaves the marker, so later steps refuse to run.

    # Stand-in for save_artifacts that always fails, to simulate a crash while saving.
    # Lets the test check that the 'in progress' marker is left behind.
    def failing_save(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(preprocessing, "save_artifacts", failing_save)
    with pytest.raises(OSError):
        preprocessing.preprocess_application_data(n_applicants=150)
    assert (processed / IN_PROGRESS_MARKER).exists()
    with pytest.raises(RuntimeError, match="has not finished"):
        completed_run_id(processed)

    # A successful run removes the marker and its metadata run ID becomes usable.
    monkeypatch.undo()
    monkeypatch.setattr(preprocessing, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(preprocessing, "PROCESSED_DIR", processed)
    preprocessing.preprocess_application_data(n_applicants=150)
    assert not (processed / IN_PROGRESS_MARKER).exists()
    metadata = json.loads((processed / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    assert completed_run_id(processed) == metadata["generated_at_utc"]


# Checks models from the current run pass, while older-run or missing models are rejected.
# The error must name the old run or the missing file.
def test_models_must_come_from_current_run(tmp_path):
    require_models_from_run(RUN, ALL_MODELS, _models_dir(tmp_path / "ok"))

    stale = _models_dir(tmp_path / "stale", run_id=OLD_RUN)
    with pytest.raises(RuntimeError, match=re.escape("trained on preprocessing run " + OLD_RUN)):
        require_models_from_run(RUN, ALL_MODELS, stale)

    missing = _models_dir(tmp_path / "missing")
    (missing / "xgboost.joblib").unlink()
    with pytest.raises(RuntimeError, match="xgboost.joblib is missing"):
        require_models_from_run(RUN, ALL_MODELS, missing)


# Checks evaluate.py stops before writing any report when the models come from an older run.
# The reports folder must not even be created.
def test_evaluation_writes_no_reports_for_models_from_an_older_run(tmp_path, monkeypatch):
    processed = _finished_processed_dir(tmp_path / "processed")
    models = _models_dir(tmp_path / "models", run_id=OLD_RUN)
    reports = tmp_path / "reports"
    monkeypatch.setattr(evaluate, "PROCESSED_DIR", processed)
    monkeypatch.setattr(evaluate, "MODELS_DIR", models)
    monkeypatch.setattr(evaluate, "REPORTS_DIR", reports)
    with pytest.raises(RuntimeError, match="do not match the current preprocessing run"):
        evaluate.evaluate_models()
    assert not reports.exists()


# Checks evaluate.py refuses to run while preprocessing is still in progress.
# No reports may be written in that case.
def test_evaluation_refuses_while_preprocessing_runs(tmp_path, monkeypatch):
    processed = _finished_processed_dir(tmp_path / "processed")
    (processed / IN_PROGRESS_MARKER).write_text("started", encoding="utf-8")
    monkeypatch.setattr(evaluate, "PROCESSED_DIR", processed)
    monkeypatch.setattr(evaluate, "MODELS_DIR", _models_dir(tmp_path / "models"))
    monkeypatch.setattr(evaluate, "REPORTS_DIR", tmp_path / "reports")
    with pytest.raises(RuntimeError, match="Preprocessing has not finished"):
        evaluate.evaluate_models()
    assert not (tmp_path / "reports").exists()


# Checks all committed metadata and report files name the same preprocessing run.
# Fails if reports from different pipeline runs are ever committed together.
def test_committed_reports_share_one_preprocessing_run():
    """The committed reports, models metadata and preprocessing metadata name the same run."""
    from src.preprocessing import PROJECT_ROOT

    # Reads one run-ID field from a committed JSON file.
    # Used to compare the run named in each metadata and report file.
    def run_of(path, key="pipeline_run_id"):
        return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8")).get(key)

    run = run_of("data/processed/preprocessing_metadata.json", "generated_at_utc")
    for path in ("models/training_metadata.json", "models/pca_training_metadata.json",
                 "reports/evaluation_metadata.json", "reports/analysis/ablation_metadata.json",
                 "reports/analysis/error_analysis_metadata.json",
                 "reports/analysis/explainability_metadata.json"):
        assert run_of(path) == run, path
    assert isinstance(pd.read_csv(PROJECT_ROOT / "reports/model_comparison.csv"), pd.DataFrame)
