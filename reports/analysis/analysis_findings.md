# Selected analysis findings

These are descriptive results from the current 61,503-row held-out set. The
analyses reuse that split and do not provide independent validation, causal
evidence, or a fairness assessment.

These three analyses were selected to answer complementary evaluation
questions: which feature groups matter (ablation), what drives model scores
(explainability), and which applicants are missed or misclassified (error
analysis).

- **Ablation:** Removing the six external-credit features reduced ROC-AUC by
  0.1288 for XGBoost and 0.1882 for Decision Tree, the largest feature-group
  drops in those comparisons. PCA ablation is by component groups, not source
  features.
- **Explainability:** The 120-row stratified SHAP sample ranks `EXT_SOURCE_2`
  and `EXT_SOURCE_3` highly for tree models. PCA explanations describe
  components rather than original variables.
- **Errors:** At the default threshold, baseline Gradient Boosting has the
  highest class-1 recall (0.6872; 1,553 missed positive cases), followed by
  Decision Tree (0.6755; 1,611 missed) and XGBoost (0.6622; 1,677 missed).
  The current AdaBoost baseline misses 1,769 of 4,965 positive cases.
  Segment error rates are in `error_rates_by_segment.csv`; they are
  descriptive and may be unstable for small groups.

The full-data pipeline was rerun for these outputs. Model deserialization
emitted scikit-learn version warnings (artifacts report 1.9.1; active
environment is 1.6.1), so regenerate models and these reports under one aligned
scikit-learn version before deployment.
