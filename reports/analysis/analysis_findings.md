# Model benchmark and selected analyses

## Run and evaluation method

This report uses pipeline run `2026-11-29T08:50:23.799395+00:00` (Python
3.12.6, scikit-learn 1.9.1, XGBoost 3.4.1). A TARGET-stratified sample of
200,000 of Home Credit's 307,511 applicants is split 80/20 into 160,000
training and 40,000 held-out test applicants (`random_state=42`). The 80
selected features become 244 model columns after preprocessing. PCA is fitted
on 50,000 training rows and keeps 50 components (86.66% of the variance).

Each model's class-1 threshold is the value that maximises F1 on 5-fold
cross-validated (out-of-fold) training scores, with ties going to the higher
threshold. Inside every fold the preprocessing and PCA are refitted on that
fold's training part only. The threshold is then applied unchanged to the
test set, so no test label is used to choose it. All ten models used
`train_cv_oof_f1_maximisation`.

The test set has 3,229 class-1 applicants out of 40,000 (8.07%). Precision,
recall and F1 below are for class 1 (payment difficulties) at the selected
threshold:

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.66 | 0.7078 | 0.1854 | 0.2030 | 0.3853 | 0.2659 | 0.8283 |
| Random Forest | 0.54 | 0.7311 | 0.2100 | 0.2043 | 0.4336 | 0.2777 | 0.8179 |
| AdaBoost | 0.61 | 0.7226 | 0.2035 | 0.1973 | 0.4283 | 0.2701 | 0.8132 |
| Gradient Boosting | 0.64 | 0.7455 | 0.2341 | 0.2192 | 0.4376 | 0.2921 | 0.8288 |
| XGBoost | 0.64 | **0.7480** | **0.2343** | **0.2279** | 0.4218 | **0.2959** | **0.8380** |
| Decision Tree PCA | 0.63 | 0.6565 | 0.1541 | 0.1667 | 0.3397 | 0.2236 | 0.8096 |
| Random Forest PCA | 0.48 | 0.7173 | 0.2000 | 0.1889 | 0.4311 | 0.2627 | 0.8047 |
| AdaBoost PCA | 0.60 | 0.6977 | 0.1818 | 0.1950 | 0.3685 | 0.2551 | 0.8262 |
| Gradient Boosting PCA | 0.60 | 0.7236 | 0.2105 | 0.1945 | 0.4546 | 0.2725 | 0.8040 |
| XGBoost PCA | 0.63 | 0.7227 | 0.2085 | 0.2102 | 0.3865 | 0.2723 | 0.8332 |

- **XGBoost is the best model** on ROC-AUC, PR-AUC, F1 and accuracy, with
  Gradient Boosting effectively tied (ROC-AUC 0.7455 vs 0.7480). XGBoost
  also trains far faster (about 1 second against about 80 seconds).
- **PCA lowered ROC-AUC and PR-AUC for all five models**, by 0.014 (Random
  Forest) to 0.051 (Decision Tree) ROC-AUC. The 50 components keep 86.7% of the variance, but some of the
  discarded variance carries signal, and tree models do not need the
  reduction.
- **Accuracy is not a useful ranking metric here.** Predicting "no payment
  difficulties" for everyone scores 91.93% accuracy and catches no class-1
  applicant. Class re-weighting deliberately gives up some accuracy to find
  about 42% of class-1 applicants, so ROC-AUC and PR-AUC are the primary
  metrics. PR-AUC of about 0.23 is roughly three times the 0.08 of random
  ranking.
- **No sign of overfitting.** Every model's test ROC-AUC is within 0.01 of its
  cross-validated training ROC-AUC (`reports/training_summary.json`).
- The tuned threshold gives a higher F1 than the default 0.5 for nine of the
  ten models (for XGBoost 0.2959 against 0.2669). Random Forest PCA is the
  exception (0.2627 against 0.2647), because its tuned threshold, 0.48, is
  close to 0.5. Default-0.5 metrics are kept in `reports/model_comparison.csv`.

## Ablation (analysis A)

Baseline ablation replaces each feature group with its training-split column
means; PCA ablation permutes a block of components across test rows, because
each component mixes all original features. Models are not retrained. F1,
recall and precision use each model's selected threshold, held fixed across
ablations. ROC-AUC change from the full input:

| Feature group removed | Decision Tree | Random Forest | AdaBoost | Gradient Boosting | XGBoost |
|---|---:|---:|---:|---:|---:|
| external_credit (6 columns) | **−0.1039** | **−0.0586** | **−0.0907** | **−0.0672** | −0.0727 |
| employment_and_organization (85) | −0.0007 | −0.0002 | 0.0000 | −0.0006 | **−0.0919** |
| demographic (23) | −0.0117 | −0.0093 | −0.0107 | −0.0144 | −0.0171 |
| housing (49) | −0.0127 | +0.0040 | 0.0000 | −0.0003 | −0.0167 |
| other (57) | −0.0011 | −0.0031 | 0.0000 | −0.0056 | −0.0224 |
| financial (6) | +0.0010 | −0.0029 | 0.0000 | −0.0063 | −0.0081 |
| application_process (18) | −0.0001 | +0.0003 | −0.0009 | −0.0009 | −0.0121 |

| Components permuted | Decision Tree PCA | Random Forest PCA | AdaBoost PCA | Gradient Boosting PCA | XGBoost PCA |
|---|---:|---:|---:|---:|---:|
| components 1–10 | −0.0502 | −0.0575 | −0.0660 | −0.0684 | −0.0638 |
| components 11–25 | **−0.0956** | **−0.0761** | **−0.0784** | **−0.0839** | **−0.0856** |
| components 26–50 | −0.0240 | −0.0235 | −0.0172 | −0.0309 | −0.0304 |

- **The six external credit-score columns matter most.** Removing them gives
  the largest drop for four of the five baseline models (0.059 to 0.104
  ROC-AUC), even though the group is only 6 of 244 columns. This agrees with
  the explainability results below.
- **XGBoost is the exception, and the reason is partly the method.** Its
  largest drop comes from employment and organization (−0.0919), where its
  class-1 recall falls to 0.004. That group is almost entirely one-hot
  columns. Replacing one-hot columns with their means gives fractional values
  that never occur in training, and XGBoost reacts much more strongly to such
  inputs than the other models. Read this number as XGBoost's sensitivity to
  that change, not as proof that occupation outweighs the credit scores.
- **For PCA models, components 11–25 matter most** (−0.076 to −0.096), more
  than the first ten, which explain the most variance. High variance is not
  the same as high predictive value, which helps explain why PCA lowered
  performance.
- These are perturbation effects on fixed models, not causal effects. Full
  results: `feature_ablation.csv` and `feature_ablation_roc_auc.png`.

## Explainability (analysis F)

SHAP values are computed for a stratified sample of 200 test applicants,
against a separate stratified background of 50 training applicants
(`random_state=42`). Tree models use exact Tree SHAP. AdaBoost uses
Permutation SHAP, whose values add up to each row's model output (largest gap
7.8e-16). Top five features by mean absolute SHAP value:

| Model | Top five features |
|---|---|
| Decision Tree | EXT_SOURCE_3, EXT_SOURCE_2, EXT_SOURCE_1, DAYS_EMPLOYED, DAYS_BIRTH |
| Random Forest | EXT_SOURCE_3, EXT_SOURCE_2, EXT_SOURCE_1, DAYS_EMPLOYED, DAYS_BIRTH |
| AdaBoost | EXT_SOURCE_2, EXT_SOURCE_3, EXT_SOURCE_1, DAYS_EMPLOYED, NAME_EDUCATION_TYPE = Higher education |
| Gradient Boosting | EXT_SOURCE_3, EXT_SOURCE_2, EXT_SOURCE_1, AMT_GOODS_PRICE, DAYS_EMPLOYED |
| XGBoost | EXT_SOURCE_3, EXT_SOURCE_2, EXT_SOURCE_1, AMT_GOODS_PRICE, AMT_CREDIT |

- **All five baseline models rank the three external credit scores as their
  top three features.** Lower scores push predictions towards payment
  difficulties. Employment length, age and, for the boosting models, the
  loan and goods amounts follow.
- **PCA models rank components, not borrower variables.** PC_20 and PC_05
  appear among the top features of all five PCA models, but a component
  mixes many original features. This loss of interpretability is a further
  cost of PCA, on top of the lower accuracy.
- PDP/ICE plots (`*_pdp_ice.png`) show how the class-1 score changes as one
  feature varies while the others stay fixed, both on average and for
  individual applicants.
- SHAP magnitudes are not comparable across models: Decision Tree, Random
  Forest and AdaBoost are explained on the class-1 probability scale,
  Gradient Boosting and XGBoost on the raw margin (log-odds) scale. All
  explanations describe model behaviour, not causal effects. Full values:
  `feature_explanations.csv` and `explainability_metadata.json`.

## Error analysis (analysis E)

Errors are counted on all 40,000 test applicants at each model's selected
threshold (the same decision rule as the benchmark table):

| Model | False positives | Missed class 1 (false negatives) | Recall | False-positive rate | Error rate |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 4,884 | 1,985 | 0.3853 | 0.1328 | 0.1717 |
| Random Forest | 5,454 | 1,829 | 0.4336 | 0.1483 | 0.1821 |
| AdaBoost | 5,627 | 1,846 | 0.4283 | 0.1530 | 0.1868 |
| Gradient Boosting | 5,034 | 1,816 | 0.4376 | 0.1369 | 0.1713 |
| XGBoost | **4,615** | 1,867 | 0.4218 | **0.1255** | **0.1621** |
| Decision Tree PCA | 5,484 | 2,132 | 0.3397 | 0.1491 | 0.1904 |
| Random Forest PCA | 5,976 | 1,837 | 0.4311 | 0.1625 | 0.1953 |
| AdaBoost PCA | 4,911 | 2,039 | 0.3685 | 0.1336 | 0.1738 |
| Gradient Boosting PCA | 6,079 | **1,761** | **0.4546** | 0.1653 | 0.1960 |
| XGBoost PCA | 4,690 | 1,981 | 0.3865 | 0.1275 | 0.1668 |

- **XGBoost makes the fewest errors overall** and raises the fewest false
  alarms. Gradient Boosting PCA misses the fewest class-1 applicants but
  raises the most false alarms, which shows the precision–recall trade-off
  between models.
- **The models mostly miss the same applicants.** Of the 45 model pairs, the
  closest are Gradient Boosting and XGBoost: 1,709 shared misses, a Jaccard
  overlap of 0.87. The least similar pair, Gradient Boosting and Decision
  Tree PCA, still overlaps 0.65. The hard cases are hard for every model,
  which suggests the missing information is not in these features, rather
  than that one model is badly tuned.

Error patterns by applicant segment for XGBoost (`error_rates_by_segment.csv`
covers all ten models):

- **External credit score:** errors fall steadily as `EXT_SOURCE_2` rises.
  In the lowest quartile the error rate is 33.2%, with 32.9% of good
  applicants falsely flagged. In the highest quartile it is 4.8%, but 91.3%
  of the few class-1 applicants there are missed. The model relies heavily
  on this score: class-1 applicants with a good external score are rarely
  caught, and good applicants with a poor score are often flagged.
- **Age:** the youngest quartile has an error rate of 24.4% and a
  false-positive rate of 21.9%, against 8.8% and 4.7% for the oldest
  quartile. The oldest quartile has the most missed class-1 applicants
  (80.6% of them are missed).
- **Other groups with higher error rates:** men (21.8% against 13.3% for
  women), working applicants (19.9%), and applicants in rented flats (25.9%)
  or living with parents (24.4%). Pensioners (9.4%) and applicants with
  higher education (9.1%) have the lowest. Each of these groups has a
  different class-1 rate, and the model flags groups with higher rates more
  often.
- Segments with very few applicants (for example 2 students, 4 unemployed,
  12 with an academic degree) are too small to interpret.

Segment rates and overlaps are descriptive. They show where the model errs,
not why, and they are not a fairness assessment. Unknown categorical
encodings are labelled `__unknown__` and tied ones `__ambiguous__`.

## Run notes

The evaluation, the three analysis scripts and all six EDA and leakage-audit
notebooks were run on the current pipeline outputs. Their metadata records
the same pipeline run ID, and the 119 automated tests pass. Recall, F1 and
ROC-AUC in the ablation and error analyses match `model_comparison.csv`
exactly for all ten models.
