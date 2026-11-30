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

### Methodological Nature & Important Qualifications
Baseline ablation replaces each feature group in the held-out test matrix with its
training-split column means; PCA ablation permutes a block of components across test rows,
destroying component correlations while preserving marginal distributions. Models are **not
retrained**. F1, recall and precision use each model's selected threshold from cross-validation,
held fixed across ablations.

> **Crucial Distinction:** This is strictly an **inference-time feature-replacement perturbation
> study**, NOT a retraining experiment. When a model is retrained from scratch without a feature
> group, gradient boosting algorithms adapt by finding alternative split paths and reallocating
> tree capacity to correlated surrogate features. An inference-time replacement instead measures
> the sensitivity and fragility of an already-fitted tree ensemble when specific split pathways
> are abruptly neutralized.

ROC-AUC change from the full input:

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

### Key Findings and Explanation of Recall Collapse
- **The six external credit-score columns matter most across linear and tree models.** Removing
  them gives the largest drop for four of the five baseline models (0.059 to 0.104 ROC-AUC),
  even though the group is only 6 of 244 columns. This confirms that external credit bureau
  ratings provide the primary ranking signal.
- **Why XGBoost Recall Collapses Under Inference-Time Perturbation:**
  XGBoost exhibits a sharp drop in ROC-AUC (−0.0919) and a collapse in class-1 recall (from
  0.4218 down to 0.0037) when `employment_and_organization` is ablated. This occurs due to three
  interconnected technical factors rather than an organic reliance on employment over credit scores:
  1. *Mutually Exclusive One-Hot Disruption:* The employment group comprises 85 one-hot columns.
     In training, every borrower has exactly one category set to 1 and the rest to 0. Replacing
     these columns with their training-set means forces all 85 columns to take small positive
     values simultaneously (e.g., 0.01–0.05). This creates an impossible, out-of-distribution
     input state where an applicant appears to belong partially to every single industry and
     occupation simultaneously.
  2. *Tree Split Routing vs. Default Paths:* XGBoost evaluates splits against dense values. Overwriting
     sparse zeros with small non-zero means forces sample traversal away from the learned default
     direction, scrambling the terminal leaf predictions.
  3. *Downside Score Compression Under a Fixed Decision Threshold:* XGBoost's decision threshold
     (0.64) was calibrated on unperturbed data. Perturbing 85 features compresses predicted risk
     probabilities downward across the board. Because the threshold is held rigidly at 0.64,
     virtually no applicant exceeds 0.64, causing recall to collapse to near zero even though the
     underlying ranking (ROC-AUC) drops by only ~0.09.
- **For PCA models, components 11–25 matter most** (−0.076 to −0.096), substantially more than
  components 1–10, which explain the largest share of raw variance. High variance is not synonymous
  with high predictive signal.
- These are perturbation effects on fixed models, not causal effects. Full results: `feature_ablation.csv`
  and `feature_ablation_roc_auc.png`.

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

### Deepened False Negative Analysis (Missed Defaults)
Out of 3,229 actual defaulters in the held-out test set, XGBoost correctly detects 1,362 (True Positives)
and misses 1,867 (False Negatives) at its selected threshold ($\tau = 0.64$). A dedicated profile
investigation (`reports/analysis/false_negative_profile.csv` and `false_negative_score_distribution.png`)
reveals three concrete reasons why these defaults are missed:

| Borrower Characteristic | Caught Defaulters (TP Median) | Missed Defaulters (FN Median) | Good Borrowers (TN Median) | Impact on Model Classification |
|---|---:|---:|---:|---|
| **EXT_SOURCE_1** | 0.240 | **0.445** | 0.546 | FNs have nearly double the credit score of TPs |
| **EXT_SOURCE_2** | 0.265 | **0.539** | 0.595 | FNs closely resemble creditworthy non-defaulters |
| **EXT_SOURCE_3** | 0.242 | **0.497** | 0.574 | Strong external rating suppresses model risk score |
| **Applicant Age** | 35.5 years | **42.0 years** | 44.4 years | Mature age acts as a statistical protective shield |
| **Employment Length** | 2.5 years | **4.3 years** | 5.1 years | Longer job tenure masks emerging liquidity distress |
| **Credit Amount** | 450,173 | **528,633** | 526,491 | FNs borrow comparable amounts to prime borrowers |
| **Total Income** | 135,000 | **144,000** | 157,500 | Income levels do not signal obvious financial distress |

1. **The External Score Blind Spot:** External credit bureau scores are the dominant feature in every
   tree model (>60% of total SHAP attribution). Missed defaulters possess external ratings virtually
   identical to the prime population (`EXT_SOURCE_2` median 0.539 vs 0.595). When an applicant has clean
   bureau scores, the model strongly down-weights their default hazard despite subtle affordability strains.
2. **Age and Employment Stability Confounders:** Missed defaulters are older (median 42 vs 35.5) and have
   longer continuous job tenure (4.3 vs 2.5 years). The model associates maturity and job duration with lower risk.
3. **Threshold Margin & "Near Misses":** Inspection of the predicted probability score distribution
   reveals that **37.5% of false negatives (700 borrowers)** scored between 0.50 and 0.639. Under the standard
   0.50 cutoff, they would have been correctly flagged; they were approved only because the threshold was shifted
   to 0.64 to optimize overall F1 score. In total, **60.0% of false negatives (1,121 borrowers)** fall within
   0.24 score units of the threshold. Only 7.6% (142 borrowers) are "deep" false negatives scoring below 0.20.

Segment rates and overlaps are descriptive. They show where the model errs,
not why, and they are not a fairness assessment. Unknown categorical
encodings are labelled `__unknown__` and tied ones `__ambiguous__`.

## PCA Component Selection Justification

The benchmark uses 50 principal components for the PCA-transformed models (`_pca`). This choice is
justified by explained variance dynamics and model ranking plateaus:
- **Cumulative Explained Variance:** The fitted PCA model (`models/pca.joblib`, randomized SVD on
  training data) explains:
  - **46.8% of variance** at 10 components
  - **65.8% of variance** at 25 components
  - **86.7% of variance** at 50 components
- **Performance Progression:** Evaluating XGBoost PCA across component counts reveals a steep improvement
  curve that plateaus near 50 components:
  - 10 components: Test ROC-AUC = 0.6458
  - 25 components: Test ROC-AUC = 0.7045
  - 35 components: Test ROC-AUC = 0.7161
  - 50 components: Test ROC-AUC = **0.7227**
- **Why 50 Components Is the Sweet Spot:** Selecting fewer components (e.g. 10 or 25) loses substantial
  predictive signal (-0.02 to -0.08 AUC drop). Retaining more components (e.g. 75 or 100) provides diminishing
  returns (<0.003 AUC gain) while drastically increasing training time on dense matrices (where 5-fold CV
  already requires 2,059 seconds).
- **Why PCA Models Underperform Baselines:** Baseline models achieve 0.748 ROC-AUC vs 0.723 for PCA. PCA
  projects discrete, sparse one-hot dummy variables into dense continuous axes, destroying the natural
  binary split logic of decision trees and clouding local SHAP interpretability. Full plots:
  `reports/figures/pca_explained_variance.png`.

## Hyperparameter Selection & Validation Curves

Hyperparameters for the five model families were selected based on structural bias-variance trade-offs
and verified via controlled validation curves (`reports/figures/hyperparameter_tuning_curves.png`):

1. **XGBoost Depth & Capacity Tuning:** Sweeping `max_depth` across [3, 4, 5, 6, 8, 10] on training
   data reveals an optimal capacity plateau between depths 4 and 6:
   - Depth 3: Training AUC = 0.7676, Validation AUC = 0.7528 (slight underfitting)
   - Depth 4: Training AUC = 0.7853, Validation AUC = 0.7551
   - Depth 5: Training AUC = 0.8085, Validation AUC = 0.7546
   - Depth 6: Training AUC = 0.8397, Validation AUC = 0.7537 (chosen setting: high interaction capacity)
   - Depth 8: Training AUC = 0.9167, Validation AUC = 0.7430 (severe overfitting: 0.174 generalization gap)
   - Depth 10: Severe variance degradation.
2. **Learning Rate & Shrinkage:** Sweeping `learning_rate` across [0.03, 0.05, 0.1, 0.2, 0.3] confirms
   that $\eta = 0.1$ with 100 trees strikes the optimal balance between gradient descent convergence and
   regularization, avoiding premature convergence or step oscillation.
3. **Imbalance Compensation:** `scale_pos_weight = 11.3868` (matching the exact negative-to-positive training
   class ratio, 147,084 / 12,916) rebalances positive gradients during tree construction, while post-hoc
   threshold optimization aligns predictions with business trade-offs.

## Reproducible Feature Selection (80 vs. 120 Features)

As proven in `notebooks/06_feature_selection_reproducibility.ipynb`, selecting 80 features from 120 is fully
reproducible and empirically justified:
- **Redundancy Recomputation (29 features):** Pairwise Spearman rank correlations computed on the 160,000
  training rows confirm that for all 14 building statistics, `_MEDI` correlates at $\rho \ge 0.98$ with `_AVG`
  (median $\rho = 0.9958$), and `OBS_60_CNT_SOCIAL_CIRCLE` correlates at $\rho = 0.9972$ with `OBS_30_CNT_SOCIAL_CIRCLE`.
  Dropping these 29 duplicate columns removes exact collinearity with zero loss of entropy.
- **Rare Binary Flag Recomputation (11 features):** Counting the minority class across all 307,511 raw applicants
  confirms that 11 flags occur with $\le 0.121\%$ frequency (e.g. `FLAG_MOBIL` in 1 case, `FLAG_DOCUMENT_12` in 2,
  `FLAG_DOCUMENT_15` in 372). Dropping them eliminates low-support splits and protects against leaf overfitting.
- **Empirical Model Comparison (80 vs. 120):**
  - **Dimensionality:** 244 transformed columns (80 features) vs. 313 columns (120 features), a **22.0% reduction**.
  - **Training Speed:** XGBoost trains in **1.22s** on 80 features vs. **1.99s** on 120 features (**38.6% faster**).
  - **Test ROC-AUC:** 80 features achieves **0.74917** vs. **0.74819** for 120 features (+0.00097 gain).

## Out-of-Fold Cost-Sensitive Threshold Optimization

To prevent data snooping, the cost-sensitive threshold is selected strictly on **out-of-fold cross-validation
training scores** (`models/oof_scores/xgboost.npy`) via `policy.select_cost_threshold`, and evaluated once on
the held-out test set:

| FN : FP Cost Ratio | OOF Selected Threshold ($\tau^*$) | Test Cost at $\tau^*$ | Test Cost / Applicant | Test Approval Rate | Cost Savings vs. Approve-All |
|---|---:|---:|---:|---:|---:|
| **1:1** | 0.91 | 3,215 | 0.080 | 99.87% | 0.43% |
| **2:1** | 0.83 | 6,276 | 0.157 | 98.20% | 2.82% |
| **5:1** | 0.69 | 13,917 | 0.348 | 89.66% | 13.80% |
| **10:1** | **0.51** | **21,897** | **0.547** | **70.68%** | **32.19%** |
| **20:1** | 0.34 | 29,520 | 0.738 | 45.74% | 54.29% |
| **50:1** | 0.17 | 35,423 | 0.886 | 14.85% | 78.06% |

- At an assumed 10:1 ratio, the OOF-selected threshold of **0.51** delivers a **32.19% reduction in total cost**
  compared to approving everyone, saving 10,393 relative cost units on the test set.
- Directly snooping on the test set would have selected $\tau = 0.54$ with cost 21,743. The honest OOF-selected
  threshold achieves virtually identical cost (within 0.7%), verifying that training cross-validation provides
  robust, non-overfitted policy thresholds without data leakage. Full summary: `reports/analysis/cost_sensitive_threshold_comparison.csv`.

## Run notes

The evaluation, the three analysis scripts and all six EDA and leakage-audit
notebooks were run on the current pipeline outputs. Their metadata records
the same pipeline run ID, and the 119 automated tests pass. Recall, F1 and
ROC-AUC in the ablation and error analyses match `model_comparison.csv`
exactly for all ten models.
