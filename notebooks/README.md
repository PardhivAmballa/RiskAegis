# RiskAegis – Notebook Guide

The original EDA notebook has been reorganized into focused notebooks. Run them in numerical order. Each notebook contains explanatory markdown and code comments written to support project understanding and viva explanations.

| Notebook | Purpose | Main outputs |
|---|---|---|
| `00_environment_and_dataset_validation.ipynb` | Verify environment, applicant IDs, target and dataset size | Validation results and target counts |
| `01_feature_inventory_and_missing_values.ipynb` | Count features, inspect data types/missingness, read official descriptions | Missing-value table and `missing_values.png` |
| `02_univariate_exploration.ipynb` | Explore individual numeric/categorical features and target distribution | Target, employment and financial distribution plots |
| `03_bivariate_relationships.ipynb` | Explore feature relationships with `TARGET` | Category/quantile target-rate plots and Spearman correlations |
| `04_financial_outlier_analysis.ipynb` | Inspect financial ranges and skewness | Quantile summaries and log-distribution plots |

## Before running

1. Put `application_train.csv` and `HomeCredit_columns_description.csv` in `data/raw/`.
2. Open the notebook from the RiskAegis project folder and select the project's `venv` Python interpreter.
3. Run each notebook from top to bottom.
4. Figures are saved under `reports/figures/`. Existing figures are not deleted by this refactor.

## Important notes

- `TARGET=1` means payment difficulties according to the Home Credit dataset definition; do not call it confirmed charge-off/default without qualification.
- `SK_ID_CURR` is an identifier, not a predictive feature.
- `DAYS_EMPLOYED=365243` is a special placeholder and must be treated separately.
- Log-transformed financial plots are for visualization; raw values are not modified.
- Bivariate rates and correlations are descriptive associations, not causal conclusions or a fairness audit.
- These notebooks perform EDA only. Model preprocessing and train/test splitting remain in `src/preprocessing.py`.

The original `01_eda_exploration.ipynb` is retained as a reference copy. The new notebooks are the recommended organized workflow.
