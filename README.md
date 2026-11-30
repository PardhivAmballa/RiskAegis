# RiskAegis

Credit-risk benchmarking and applicant scoring using Home Credit's
application data. The non-UI pipeline, three selected analyses, and Streamlit
application are implemented.

## Dataset setup

Download `application_train.csv` and (for EDA feature descriptions)
`HomeCredit_columns_description.csv` from the
[Home Credit Default Risk Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk/data).
Place them under `data/raw/`; the required training file path is
`data/raw/application_train.csv`. Do not commit the raw dataset, archives,
processed matrices, or model binaries; `.gitignore` excludes these artifacts.

The application table contains 307,511 unique applicants, 122 columns
(120 input features, `SK_ID_CURR`, and `TARGET`), and 67 input features with
missing values. `TARGET=1` represents payment difficulties on early loan
installments, not necessarily a confirmed charge-off.

## Exploratory data analysis

Six notebooks in `notebooks/` (run in order; see `notebooks/README.md`) are
saved with their outputs, and save 25 figures to `reports/figures/`:

| Notebook | What it shows |
|---|---|
| `00_environment_and_dataset_validation` | 307,511 unique applicants, no missing or duplicate IDs; 282,686 class 0 and 24,825 class 1 (8.07%) |
| `01_feature_inventory_and_missing_values` | 120 predictors (65 float, 39 integer, 16 text); 67 have missing values (`missing_values.png`) |
| `02_univariate_exploration` | Target, employment and financial-amount distributions |
| `03_bivariate_relationships` | Payment-difficulty rate by category and by quantile (`default_rate_by_*.png`); the strongest Spearman correlations with `TARGET` are `EXT_SOURCE_3` (−0.166), `EXT_SOURCE_1` (−0.151) and `EXT_SOURCE_2` (−0.147) |
| `04_financial_outlier_analysis` | Heavy right skew in amounts (e.g. `AMT_INCOME_TOTAL` median 147,150 but maximum 117,000,000) and log-scale plots |
| `05_leakage_audit` | Timing review of the 80 selected features and a single-feature leakage screen (see below) |

Notebooks 00–04 read the full raw file; notebook 05 needs
`src/preprocessing.py` to have run first.

## Methodology and leakage controls

- Keep `SK_ID_CURR` only for traceability; exclude it and `TARGET` from model
  inputs. Use only application-time data; do not join post-approval repayment,
  recovery, or collections data.
- Convert `DAYS_EMPLOYED=365243` to missing and retain an indicator.
  `CODE_GENDER=XNA` is a literal category, not a null, and remains a distinct
  encoded level.
- Impute numerical values with training medians and missingness indicators;
  impute categorical values as `__MISSING__`. Fit preprocessing only on the
  training split.
- Keep the full raw CSV unchanged. To cut compute while staying
  representative, draw a TARGET-stratified sample of **200,000 applicants**
  (`random_state=42`, saved as `data/processed/application_train_200k.csv`)
  and keep **80 of the 120 original features** (`src/feature_selection.py`;
  the reason for every kept group and every excluded feature is saved to
  `data/processed/selected_features.json`). Excluded: 29 exact duplicates
  (housing `_MODE`/`_MEDI` copies, `OBS_60_CNT_SOCIAL_CIRCLE`) and the 11
  rarest near-constant flags. No feature is dropped for having missing values,
  and none needed removing for leakage. One-hot encoding expands the 80
  features to 244 model columns.
- **Leakage audit** (`notebooks/05_leakage_audit.ipynb`): every selected
  feature is checked against Home Credit's official description for when it
  is recorded (none is recorded after the application; the external scores
  `EXT_SOURCE_1/2/3` are the one documented assumption), and a single-feature
  ROC-AUC screen on training rows finds no feature near the 0.9 warning level
  (the strongest is `EXT_SOURCE_3` at about 0.68). Home Credit's repayment and
  balance-history tables are deliberately not used.
- Use a stratified 80/20 train/test split (160,000 / 40,000,
  `random_state=42`). Class-1 thresholds are chosen by F1 (ties prefer the
  higher threshold) on 5-fold cross-validated (out-of-fold) predictions on the
  training rows. Inside each fold, the imputers, scaler, one-hot encoder and
  (for PCA models) the PCA are refitted on that fold's training part only, so
  no held-out fold leaks into its own transforms. Final models are then refit
  on all 160,000 training rows; the held-out test set is never used for
  threshold selection.
  Evaluation also reports the default 0.5-threshold metrics.
- Train Decision Tree, Random Forest, AdaBoost, Gradient Boosting, and
  XGBoost, plus PCA-50 variants, all on the same 160,000 training rows. PCA is
  fit on a reproducible 50,000-row training sample (to bound memory) and
  transforms the training and test data in batches.
- Handle class imbalance with class weights for Decision Tree/Random Forest,
  inverse-frequency sample weights for AdaBoost/Gradient Boosting, and
  `scale_pos_weight` for XGBoost. Scores are not calibrated probabilities.

## Reproduce the pipeline

Run in PowerShell from the repository root. Keep the environment aligned with
the serialized sklearn artifacts (`scikit-learn==1.9.1`) to avoid
`InconsistentVersionWarning` during model loading:

The verified project environment is Python 3.12.6, scikit-learn 1.9.1,
NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, and XGBoost 3.4.1.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe src\preprocessing.py
.\venv\Scripts\python.exe src\train_models.py
.\venv\Scripts\python.exe src\evaluate.py
.\venv\Scripts\python.exe src\analysis\ablation.py
.\venv\Scripts\python.exe src\analysis\explainability.py
.\venv\Scripts\python.exe src\analysis\error_analysis.py
.\venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\0*.ipynb
.\venv\Scripts\python.exe -m pytest tests -q
```

For SHAP runtime control, `explainability.py` accepts `--sample-size`,
`--background-size`, and `--random-state`. Its default is a stratified
200-applicant test sample and a separate stratified 50-applicant training
background.

Each pipeline script prints one success line (details go to `models/` and
`reports/`) or, on failure, the error and traceback to stderr with exit code 1.
`train_models.py --verbose` prints per-model progress, and training writes a
compact summary to `reports/training_summary.json`. `--cv-folds` (default 5)
sets the folds used for threshold selection; `--cv-folds 0` skips it and
evaluation falls back to the 0.5 threshold.

## Pipeline Handoff & Artifacts

- `data/processed/X_{train,test}.npz` are sparse CSR matrices with
  `y_{train,test}.npy` targets and matching applicant-ID arrays.
  `preprocessor.joblib`, `preprocessing_metadata.json`,
  `feature_metadata.json`, and `artifact_manifest.json` document the fitted
  transform, feature order, shapes, split, and runtime.
- `models/{decision_tree,random_forest,adaboost,gradient_boosting,xgboost}.joblib`
  and matching `_pca.joblib` files are the ten fitted classifiers.
  `pca.joblib` and `X_{train,test}_pca.npy` contain the shared PCA
  transform and matrices. Training durations, parameters, imbalance settings,
  feature counts, and preprocessing run IDs are recorded in
  `models/training_metadata.json` and `models/pca_training_metadata.json`.
- `reports/model_comparison.csv` and `.json` report test ROC-AUC, PR-AUC,
  precision, recall, F1, confusion matrices, and classification reports.
  Thresholds are selected on out-of-fold training scores
  (`models/oof_scores/`) and then applied to test scores. `reports/evaluation_metadata.json` records split sizes, selected
  thresholds, sklearn version, and preprocessing run ID.
- `src/thresholds.py` reads those selected thresholds back, so the ablation
  and error analyses and the UI's High-risk/Low-risk labels all use the same
  decision rule as `model_comparison.csv` (the UI falls back to 0.5 only if
  `evaluation_metadata.json` is missing). Run `evaluate.py` before the
  analyses.
- The only selected analyses are:
  - **Ablation:** `reports/analysis/feature_ablation.csv` and
    `feature_ablation_roc_auc.png`; baseline groups use training-column means,
    while PCA component groups are permuted across held-out rows.
  - **Explainability:** `feature_explanations.csv`, model SHAP summary plots,
    and PDP/ICE plots. Background rows come from training, explained rows from
    test. Tree models use exact Tree SHAP; AdaBoost (unsupported by Tree SHAP)
    uses Permutation SHAP, whose values are checked to add up exactly to each
    row's model output (Kernel SHAP was dropped after its regression became
    singular on collinear one-hot columns). Scale is recorded per model
    (class-1 probability for forests and AdaBoost; raw margin/log-odds for
    gradient boosting and XGBoost).
  - **Error analysis:** false-positive/false-negative counts, segment rates,
    and pairwise missed-default overlap in `error_summary.csv`,
    `error_rates_by_segment.csv`, and `false_negative_overlap.csv`. Deepened false-negative
    profiling and score distribution breakdown in `false_negative_profile.csv` and
    `reports/figures/false_negative_score_distribution.png`.
  - **Cost-sensitive policy:** Out-of-fold cross-validated threshold selection in
    `src/policy.py` (`select_cost_threshold`) and evaluation summary in
    `reports/analysis/cost_sensitive_threshold_comparison.csv`.
  - **Executive Memo:** Standalone one-page memorandum for the Head of Risk in
    `reports/head_of_risk_memo.md`.
- `reports/analysis/analysis_findings.md` holds the written results and
  interpretation of the benchmark and all analyses for the current
  run (including feature selection reproducibility, ablation qualification, PCA explained variance,
  hyperparameter tuning curves, and cost-sensitive threshold selection). Analysis results on the held-out set are descriptive, not causal or
  fairness assessments.

## Results

Pipeline run `2026-11-29T08:50:23.799395+00:00`: 160,000 training and 40,000
test applicants (3,229 class 1, 8.07%), 244 model columns; PCA-50 keeps
86.7% of the variance. Test-set metrics; the threshold is each model's
5-fold cross-validation choice, and precision, recall and F1 are for class 1
at that threshold:

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.66 | 0.7078 | 0.1854 | 0.2030 | 0.3853 | 0.2659 |
| Random Forest | 0.54 | 0.7311 | 0.2100 | 0.2043 | 0.4336 | 0.2777 |
| AdaBoost | 0.61 | 0.7226 | 0.2035 | 0.1973 | 0.4283 | 0.2701 |
| Gradient Boosting | 0.64 | 0.7455 | 0.2341 | 0.2192 | 0.4376 | 0.2921 |
| XGBoost | 0.64 | **0.7480** | **0.2343** | 0.2279 | 0.4218 | **0.2959** |
| Decision Tree PCA | 0.63 | 0.6565 | 0.1541 | 0.1667 | 0.3397 | 0.2236 |
| Random Forest PCA | 0.48 | 0.7173 | 0.2000 | 0.1889 | 0.4311 | 0.2627 |
| AdaBoost PCA | 0.60 | 0.6977 | 0.1818 | 0.1950 | 0.3685 | 0.2551 |
| Gradient Boosting PCA | 0.60 | 0.7236 | 0.2105 | 0.1945 | 0.4546 | 0.2725 |
| XGBoost PCA | 0.63 | 0.7227 | 0.2085 | 0.2102 | 0.3865 | 0.2723 |

XGBoost and Gradient Boosting lead; PCA lowered ROC-AUC and PR-AUC for all
five models. Test ROC-AUC is within about 0.01 of each model's
cross-validated training ROC-AUC (`reports/training_summary.json`).
Test accuracy ranges from 80.4% to 83.8% (XGBoost), but it is not a useful
ranking metric here: predicting "no payment difficulties" for everyone would
score 91.9% while catching no class-1 applicant. ROC-AUC and PR-AUC are the
primary metrics. See `reports/analysis/analysis_findings.md` for the full
results and interpretation.

## Streamlit UI

The UI loads saved artifacts and reports; it never trains models:

```powershell
.\venv\Scripts\streamlit.exe run app\streamlit_app.py
```

The app has six pages: **Dashboard** (dataset overview and EDA),
**Single Applicant** and **Batch Prediction** (scoring, with a per-applicant
Tree SHAP explanation and downloadable report), **Risk Policy Simulator**
(cost-sensitive threshold trade-off), **Model Comparison** (model/PCA
benchmark, ablation, error and segment analysis) and **Explainability**
(SHAP with PDP/ICE). The app reads model metrics from `reports/`, transformed
features and splits from `data/processed/`, and saved estimators from `models/`.
Target-free applicant scoring uses the saved training-fitted preprocessor.

## Limitations

Home Credit's target is an early-payment-difficulty label, not a verified
loss. Class-weighted scores are uncalibrated; use them to rank rather than as
literal default probabilities. The analyses do not establish causal effects
or fairness. The policy simulator's cost ratios are illustrative, not actual
financial losses. The project brief and marking scheme are the two PDFs in the
repository root.
