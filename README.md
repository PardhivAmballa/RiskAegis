# RiskAegis
Intelligent Credit Risk Assessment &amp; Loan Default Prediction Engine with Model Benchmarking, SHAP Explainability, and Streamlit UI.

## Pipeline Handoff &amp; Artifacts

Run all commands from the project root with the project virtual environment:

```powershell
python src/preprocessing.py
python src/train_models.py
python src/evaluate.py
```

- Preprocessing reads `data/raw/application_train.csv`, excludes `SK_ID_CURR`,
  separates `TARGET`, fits only on the stratified 80% training split, and writes
  sparse/NumPy outputs plus `preprocessor.joblib` to `data/processed/`.
- Training reads `data/processed/X_train.npz` and `y_train.npy`, saves baseline
  and 50-component PCA models as `*.joblib` in `models/`, and writes
  `training_metadata.json` and `pca_training_metadata.json`.
- Evaluation reads the saved test split and all matching model artifacts, then
  writes `reports/model_comparison.{csv,json}` and per-model reports in
  `reports/evaluation/`. The test split has 61,503 rows; class 1 is the
  payment-difficulty target.

Downstream ablation, explainability, error analysis, and Streamlit code should
read `data/processed/preprocessing_metadata.json` and
`data/processed/feature_metadata.json` for schemas, `models/*.joblib` for
models, and `reports/model_comparison.json` for held-out metrics. Use
`SK_ID_CURR` from `applicant_ids_*.npy` only for traceability, never as a model
feature.

## Current Validation & Streamlit Handoff

The saved artifacts describe the full Home Credit split: 246,008 training rows,
61,503 test rows, and 307 transformed features. The fitted
`data/processed/preprocessor.joblib` accepts 121 input columns; load it with
`joblib.load`, pass applicant input in the saved feature order, and feed the
transformed row to a selected baseline model in `models/`. PCA models instead
require the saved PCA transform (`models/pca.joblib`) before prediction.

This checkout currently has no `data/raw/application_train.csv` or
`data/processed/X_train.npz`. Therefore full preprocessing and retraining are
blocked until the raw CSV is restored. Evaluation and all three analysis
scripts were run successfully using the saved test split and trained models:

```powershell
python src/evaluate.py
python -m src.analysis.ablation
python -m src.analysis.explainability --sample-size 120
python -m src.analysis.error_analysis
```

They produced non-empty comparison/evaluation files and analysis tables/plots
under `reports/` and `reports/analysis/`. The explainability run uses a
stratified 120-applicant sample. The UI can be implemented against the saved
preprocessor and baseline model artifacts; restoring the raw CSV is required
to reproduce preprocessing and training from scratch. Generated dataset
matrices and model binaries are excluded by `.gitignore`; no staged or
untracked files were present during this validation.
