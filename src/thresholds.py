"""Read the class-1 decision thresholds that evaluate.py selected.

evaluate.py picks one threshold per model by maximising class-1 F1 on
out-of-fold (cross-validated) training scores and saves it in
reports/evaluation_metadata.json. The analyses and the prediction UI read the
same file, so every hard High-risk/Low-risk label in the project uses the same
decision rule as reports/model_comparison.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_THRESHOLD = 0.5
EVALUATION_METADATA = "evaluation_metadata.json"


# Returns {model name: selected threshold} from reports/evaluation_metadata.json.
# Raises FileNotFoundError / ValueError when the file is missing or from another pipeline run.
def load_selected_thresholds(reports_dir: Path, run_id: str | None = None) -> dict[str, float]:
    """Load the evaluation-selected thresholds; optionally require a matching pipeline run."""
    path = Path(reports_dir) / EVALUATION_METADATA
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/evaluate.py` first so the "
            "cross-validation-selected thresholds exist."
        )
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if run_id is not None and metadata.get("pipeline_run_id") != run_id:
        raise ValueError(
            f"{path} belongs to pipeline run {metadata.get('pipeline_run_id')!r}, "
            f"not {run_id!r}. Re-run `python src/evaluate.py`."
        )
    return {
        name: float(entry["selected_threshold"])
        for name, entry in metadata.get("models", {}).items()
    }


# Like load_selected_thresholds(), but falls back to 0.5 for every model when the file is unusable.
# Used by the prediction UI, which must keep working before evaluate.py has been run.
def thresholds_or_default(reports_dir: Path) -> dict[str, float]:
    try:
        return load_selected_thresholds(reports_dir)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError):
        return {}


# Converts class-1 scores into 0/1 labels: score >= threshold means class 1 (high risk).
def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(scores, dtype=float) >= threshold).astype(int)
