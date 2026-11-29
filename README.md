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
  features to roughly 230 model columns.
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

The verified project environment is Python 3.13.1, scikit-learn 1.9.1,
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
    `error_rates_by_segment.csv`, and `false_negative_overlap.csv`.
- `reports/analysis/analysis_findings.md` summarizes the latest metrics and
  interpretation. Analysis results on the held-out set are descriptive, not
  causal or fairness assessments.

> **Stale until the pipeline is re-run.** The numbers below come from the
> earlier full-data 70/10/20 run (215,257 / 30,751 / 61,503 applicants, all
> 120 features, 313 transformed columns). They will change once
> preprocessing, training and evaluation are re-run on the 200,000-applicant,
> 80-feature setup; update this section and `analysis_findings.md` then.

Previous full-run snapshot (pipeline run
`2026-11-27T17:33:23.221871+00:00`; test metrics use validation-selected
thresholds):

| Model | ROC-AUC | PR-AUC | Class-1 F1 |
|---|---:|---:|---:|
| Decision Tree | 0.7124 | 0.1908 | 0.2715 |
| Random Forest | 0.7298 | 0.2063 | 0.2786 |
| AdaBoost | 0.7294 | 0.2101 | 0.2755 |
| Gradient Boosting | 0.7528 | 0.2427 | 0.3053 |
| XGBoost | **0.7564** | **0.2475** | 0.3047 |
| Decision Tree PCA | 0.6614 | 0.1503 | 0.2259 |
| Random Forest PCA | 0.7215 | 0.1977 | 0.2676 |
| AdaBoost PCA | 0.6988 | 0.1806 | 0.2509 |
| Gradient Boosting PCA | 0.7257 | 0.2058 | 0.2733 |
| XGBoost PCA | 0.7273 | 0.2100 | 0.2778 |

PCA lowered ROC-AUC and PR-AUC for all five corresponding models in this run.
The selected threshold maximizes validation F1 and is applied to test scores;
the report also provides default-0.5 metrics. See the analysis findings for
the ablation, SHAP/PDP/ICE, and false-negative results and their limitations.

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
financial losses. No separate project brief or rubric PDF is stored in this
repository.
