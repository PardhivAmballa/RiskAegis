# Full-data benchmark and selected analyses

## Run and evaluation method

This report uses pipeline run `2026-11-27T17:33:23.221871+00:00`, generated
with Python 3.13.1 and scikit-learn 1.9.1. The source has 307,511 applicants;
the stratified split contains 215,257 training, 30,751 validation, and 61,503
held-out test rows. Preprocessing produces 313 features. PCA was fit on 50,000
training rows and retains 50 components (85.50% explained variance).

Each model's class-1 threshold was selected by maximizing F1 on validation
scores, with ties preferring the higher threshold, then applied unchanged to
the test set. No test labels or scores were used for threshold selection. All
ten models used `val_f1_maximisation`; the legacy 0.5 fallback was not used.
The table reports held-out test ROC-AUC and PR-AUC, plus F1 and recall at the
validation-selected threshold. Default-0.5 metrics are also preserved in
`reports/model_comparison.csv`.

| Model | Threshold | ROC-AUC | PR-AUC | F1 | Class-1 recall |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.62 | 0.7124 | 0.1908 | 0.2715 | 0.4661 |
| Random Forest | 0.54 | 0.7298 | 0.2063 | 0.2786 | 0.4457 |
| AdaBoost | 0.61 | 0.7294 | 0.2101 | 0.2755 | 0.4079 |
| Gradient Boosting | 0.65 | 0.7528 | 0.2427 | 0.3053 | 0.4252 |
| XGBoost | 0.64 | **0.7564** | **0.2475** | 0.3047 | 0.4350 |
| Decision Tree PCA | 0.64 | 0.6614 | 0.1503 | 0.2259 | 0.3577 |
| Random Forest PCA | 0.53 | 0.7215 | 0.1977 | 0.2676 | 0.3684 |
| AdaBoost PCA | 0.60 | 0.6988 | 0.1806 | 0.2509 | 0.4236 |
| Gradient Boosting PCA | 0.64 | 0.7257 | 0.2058 | 0.2733 | 0.3561 |
| XGBoost PCA | 0.63 | 0.7273 | 0.2100 | 0.2778 | 0.3964 |

PCA lowered ROC-AUC and PR-AUC for every matching model in this run. XGBoost
had the highest ROC-AUC and PR-AUC; Gradient Boosting had the highest F1 among
baseline models at the selected threshold. The minority class comprises 4,965
of 61,503 test rows (8.07%), so precision/recall trade-offs remain important.

## Ablation

Baseline ablation replaces each selected feature group with training-split
column means. Across all five baseline models, removing `external_credit`
caused the largest ROC-AUC drop, ranging from 0.0587 (Random Forest) to 0.1103
(Decision Tree). For PCA models, component groups are permuted across held-out
rows because a PCA component is a mixture of source features; removing
components 26–50 caused the largest ROC-AUC drop for each PCA model, from
0.0623 (AdaBoost PCA) to 0.0896 (XGBoost PCA). These are descriptive
perturbation effects, not causal feature effects. See
`feature_ablation.csv` and `feature_ablation_roc_auc.png`.

## Explainability

SHAP uses a stratified 200-row held-out sample and an independent 50-row
training background. Among baseline models, the three external-source scores
(`EXT_SOURCE_1`, `EXT_SOURCE_2`, and `EXT_SOURCE_3`) rank highly across the
model explanations; XGBoost also ranks `AMT_GOODS_PRICE` and
`DAYS_ID_PUBLISH` highly. PCA explanations rank components (often PC_09), not
original borrower variables. SHAP magnitudes are not directly comparable
across models: tree/forest/AdaBoost outputs use class-1 probability, while
Gradient Boosting and XGBoost use raw margin/log-odds. PDP/ICE plots show
changes in class-1 predicted scores for selected features; they do not
establish causal effects. Full values and scale labels are in
`feature_explanations.csv`; the plots and sample/background details are in
this directory and `explainability_metadata.json`.

## Error analysis

The error report uses each saved estimator's `predict()` rule (its default
decision rule), not the validation-tuned evaluation threshold. On the common
61,503-row test set, AdaBoost PCA had the highest class-1 recall (0.6892,
1,543 missed defaults), followed closely by Gradient Boosting (0.6866, 1,556
missed defaults). Random Forest PCA had the lowest recall (0.4320, 2,820
missed defaults). Decision Tree generated the most false positives (20,037).
The pairwise false-negative table contains all 45 comparisons among the ten
models. Unknown categorical encodings are labeled `__unknown__`; tied
categorical encodings are labeled `__ambiguous__`. Segment rates and overlap
are descriptive and should not be treated as fairness or causal conclusions.

## Artifact/runtime notes

Fresh evaluation and all three selected analysis scripts completed
successfully. Their metadata records the same preprocessing run ID, split
sizes, feature count, Python, and scikit-learn versions. Loading the saved
estimators under scikit-learn 1.9.1 produced no `InconsistentVersionWarning`.
The final headless plotting run completed without Python exceptions,
scikit-learn version warnings, or SHAP numerical warnings. The live Streamlit
browser did report a Vega-Lite specification/renderer version warning
(specification 5.20.1, renderer 6.5.0); the tested charts rendered.
