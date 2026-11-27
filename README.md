# RiskAegis

Intelligent Credit Risk Assessment & Loan Default Prediction Engine with model
benchmarking, SHAP explainability, and a planned Streamlit UI.

## Dataset setup

Use the [Home Credit Default Risk dataset on Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data).
Download `application_train.csv` and `HomeCredit_columns_description.csv` and
place them in `data/raw/`. Do not commit raw data, archives, processed matrices,
or trained model binaries; `.gitignore` excludes these artifacts.

The application table contains 307,511 unique applicants, 122 columns (120
input features, `SK_ID_CURR`, and `TARGET`), and no missing or duplicate
applicant IDs. The target distribution is 282,686 `TARGET=0` and 24,825
`TARGET=1`; 67 of the 120 raw input features contain missing values. Home
Credit defines `TARGET=1` as payment difficulties based on qualifying late
payments on early loan installments; it is not necessarily a confirmed
charge-off. The completed EDA and figures are in
[`notebooks/01_eda_exploration.ipynb`](notebooks/01_eda_exploration.ipynb) and
`reports/figures/`.

The EDA notebook's existing cells use paths relative to `notebooks/`; set the
notebook kernel working directory to that folder when rerunning them. The
notebook and its existing figures are preserved.

## Method and leakage controls

- `SK_ID_CURR` is retained separately for traceability and never used as a
  model feature. `TARGET` is split from the inputs.
- The application table is used without joining post-approval repayment,
  recovery, or collections data. `DAYS_EMPLOYED=365243` is treated as a
  placeholder: it is replaced with missing and accompanied by a binary flag.
- No feature is dropped for high missingness or extreme values. Numerical
  values use training-only median imputation, missingness indicators, and
  sparse-compatible scaling. Categorical missing values are retained as an
  explicit `__MISSING__` category before one-hot encoding.
- An 80:20 stratified split with `random_state=42` is used. Imputers, encoder,
  scaler, and PCA are fit using training data only. PCA is fit on a reproducible
  50,000-row training sample and transforms the held-out test data in batches.
- Application data is one row per applicant, but this dataset does not include
  every lending outcome or post-origination event. Results should not be
  interpreted as confirmed charge-off predictions or causal explanations.

## Reproduce the non-UI pipeline

Run from the repository root after installing `requirements.txt` and placing
the dataset files as described above:

```powershell
python src/preprocessing.py
python src/train_models.py
python src/evaluate.py
python src/analysis/ablation.py
python src/analysis/explainability.py
python src/analysis/error_analysis.py
```

Training benchmarks Decision Tree, Random Forest, AdaBoost, Gradient Boosting,
and XGBoost, with and without 50-component PCA. Decision Tree and Random
Forest use class weights; AdaBoost and Gradient Boosting use inverse-frequency
sample weights; XGBoost uses
`scale_pos_weight`. Earlier model artifacts predated the explicit categorical
missing-category handling in `preprocessing.py` and the AdaBoost initial
class-balanced-weight correction in `train_models.py`; current artifacts were
regenerated from the full dataset using the updated pipeline.

## Handoff artifacts and findings

- `data/processed/X_train.npz`, `X_test.npz`: sparse CSR matrices with 246,008
  training and 61,503 held-out rows (313 transformed features).
- `y_train.npy`, `y_test.npy` and `applicant_ids_train.npy`,
  `applicant_ids_test.npy`: targets and separate IDs aligned row-for-row with
  the matrices. `preprocessor.joblib`, `preprocessing_metadata.json`, and
  `feature_metadata.json` document the fitted transform and feature order.
- `X_train_pca.npy`, `X_test_pca.npy`, and `models/pca.joblib`: 50-component
  PCA representation and fitted transform. The current PCA fit retained
  85.72% of variance.
- `models/{decision_tree,random_forest,adaboost,gradient_boosting,xgboost}.joblib`
  and matching `_pca.joblib` files are the ten model artifacts. Training
  durations and parameters are recorded in `models/training_metadata.json`
  and `models/pca_training_metadata.json`.
- `reports/model_comparison.csv` and `.json` contain accuracy, precision,
  recall, F1, ROC-AUC, PR-AUC, confusion matrices, and classification reports.
  XGBoost has the best baseline ROC-AUC/PR-AUC (0.7580/0.2467); Gradient
  Boosting has the highest baseline class-1 recall (0.6872; 1,553 missed
  defaults). The best PCA ROC-AUC/PR-AUC is also XGBoost (0.7315/0.2106),
  below its non-PCA result. PCA did not improve ROC-AUC or PR-AUC for any
  model.
- All three selected analyses cover the five baselines and their five PCA
  variants. Ablation results are in `reports/analysis/feature_ablation.csv`;
  removing the six external-credit features caused the largest ROC-AUC drops
  (−0.1288 for XGBoost and −0.1882 for Decision Tree). SHAP/native importance
  tables and plots are in `feature_explanations.csv` and `*_shap_summary.png`;
  `EXT_SOURCE_2` and `EXT_SOURCE_3` rank highly for tree models, while PCA
  explanations refer to components rather than original variables. Error
  counts and segment rates are in `error_summary.csv` and
  `error_rates_by_segment.csv`.
  The current AdaBoost baseline misses 1,769 of 4,965 held-out positive cases;
  Gradient Boosting misses 1,553. Analyses use the
  held-out split for descriptive comparison, not as an independent validation
  set or a causal/fairness assessment. See
  [`reports/analysis/analysis_findings.md`](reports/analysis/analysis_findings.md).

## Streamlit UI and inference

Launch from the repository root (after the pipeline above has produced
`data/processed/preprocessor.joblib` and the `models/*.joblib` files):

```powershell
streamlit run app/streamlit_app.py
```

Pages:
- **Dashboard**: overview, model rankings, and risk distribution.
- **Single Applicant**: prediction, with an exact Tree SHAP local explanation
  for the baseline tree and boosting models and a downloadable HTML/CSV
  assessment report.
- **Batch Prediction**: score a CSV of applicants.
- **Risk Policy Simulator**: a threshold slider, confusion matrix and
  precision/recall/F1, and a cost comparison in relative FN:FP cost units
  (default 10:1), run on the saved held-out split or an uploaded labelled CSV.
- **Model Comparison**
- **Explainability**

The comparison, explainability and ranking views read the committed
`reports/` files. Everything that scores applicants needs the saved artifacts,
and shows an explicit message, never placeholder output, when they are missing.
The UI never trains models. Policy costs are illustrative relative units, not
financial losses. The held-out split is also the model-comparison set, so
threshold results are retrospective, not an independent validation.

`src/predict.py` (`RiskPredictor`) is the inference layer used by the UI. It
accepts raw application-table columns without `TARGET`, applies the same
`apply_feature_handling` step as training (employment placeholder → missing +
flag) and the saved training-fitted `ColumnTransformer`, so absent fields are
imputed exactly as in training. It rejects rows with non-numeric values in
numeric columns, and it supports the baseline models and, when
`models/pca.joblib` exists, the PCA models. Command-line use:
`python src/predict.py --input applicants.csv --model xgboost --output scored.csv`.
The UI shows the class-1 model score as a "Default Risk Score": the models are
class-weighted and uncalibrated, so this is not a probability of default. The
risk classification uses each model's own `predict()` decision rule, the same
rule used in `reports/model_comparison.csv`.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest tests -q`
from the repository root. Most tests use small synthetic artifacts built in a
temporary directory, which check the plumbing, not model quality.
`test_real_artifacts_reproduce_saved_test_matrix` runs only when the real
artifacts and `application_train.csv` are present.

## Validation note

The full-data preprocessing, all ten model fits (five baseline and five PCA),
evaluation, and the three selected analyses completed with exit code 0 on the
current local dataset. Model loading emitted scikit-learn
`InconsistentVersionWarning` messages: the artifacts report version 1.9.1,
while the active Python environment has version 1.6.1. Keep training and
inference scikit-learn versions aligned and regenerate model/evaluation
artifacts together before relying on them in deployment.
