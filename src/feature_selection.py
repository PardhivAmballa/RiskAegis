"""Fixed selection of 80 of the 120 original Home Credit application features.

The selection is a documented design decision, not something re-computed on
each run, so every model and every run uses exactly the same 80 columns.

How the list was chosen
-----------------------
Evidence came from three places, none of which uses the held-out test labels:

* ``data/raw/HomeCredit_columns_description.csv`` for each column's meaning.
* Label-free statistics on the full raw table (missing rates, how rare each
  binary flag is).
* Target statistics computed only on the 160,000 training rows of the same
  stratified 200k sample / 80:20 split that ``preprocessing.py`` makes
  (univariate signal, default rate with vs without a missing value, and
  Spearman correlation between features).

Two rules remove exactly 40 features; everything else is kept:

1. **Exact redundancy (29).** The housing block records 14 building
   statistics three times (``_AVG``, ``_MODE``, ``_MEDI``). The mode and median
   copies are almost perfectly correlated with the mean (|Spearman rho| ~ 1 on
   training rows), so only ``_AVG`` is kept. ``OBS_60_CNT_SOCIAL_CIRCLE`` is
   dropped for the same reason (rho = 0.997 with ``OBS_30_CNT_SOCIAL_CIRCLE``).
2. **Near-constant flags (11).** The 11 rarest binary flags are set for at most
   0.121% of applicants (372 of 307,511; ``FLAG_MOBIL`` differs for a single
   applicant). They are too rare for a tree split to learn from reliably.

Missing values were never a reason to exclude a feature. Missingness is
informative here (for example, 9.1% of applicants with missing housing data had
payment difficulties versus 7.0% with data), so features such as
``EXT_SOURCE_1`` (56% missing) and the housing ``_AVG`` columns are kept and
the preprocessor adds a missing-value indicator for them.

Leakage review: every column of ``application_train.csv`` describes the
applicant or the application at the time of the application (amounts,
demographics, documents supplied, pre-application credit-bureau enquiries,
external scores). No column records repayments, recoveries or collections, so
no feature had to be removed for leakage. Post-approval information lives in
Home Credit's other tables (``installments_payments``, ``POS_CASH_balance``,
``credit_card_balance``), which this project deliberately does not use.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- selected (80)
# Each group: (why it is kept, its features in original column order).
SELECTION_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "loan_and_financial": (
        "Core affordability information: loan type, income, credit, annuity and goods price. "
        "AMT_GOODS_PRICE is kept although it correlates with AMT_CREDIT (rho 0.985) because the "
        "credit-to-goods relationship (how much is borrowed beyond the item price) carries signal.",
        ("NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"),
    ),
    "demographic_household": (
        "Applicant age, education, family situation and household size. DAYS_BIRTH is one of the "
        "strongest single predictors. CODE_GENDER is kept for predictive completeness; its use "
        "would need a fairness review before any real lending decision.",
        ("CODE_GENDER", "CNT_CHILDREN", "NAME_TYPE_SUITE", "NAME_EDUCATION_TYPE",
         "NAME_FAMILY_STATUS", "DAYS_BIRTH", "CNT_FAM_MEMBERS"),
    ),
    "assets": (
        "Ownership of a car and real estate. OWN_CAR_AGE is 66% missing, but missing means "
        "'no car' and its default rate differs (8.5% vs 7.2%), so it is kept with an indicator.",
        ("FLAG_OWN_CAR", "FLAG_OWN_REALTY", "OWN_CAR_AGE"),
    ),
    "income_and_employment": (
        "Income source, employment length, occupation and employer type. DAYS_EMPLOYED keeps the "
        "existing 365243-placeholder handling (missing value plus DAYS_EMPLOYED_IS_PLACEHOLDER). "
        "OCCUPATION_TYPE is 31% missing and its missing level has its own default rate.",
        ("NAME_INCOME_TYPE", "DAYS_EMPLOYED", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
         "OCCUPATION_TYPE", "ORGANIZATION_TYPE"),
    ),
    "identity_and_contact_stability": (
        "How recently the applicant changed registration, ID document and phone, and which "
        "contact details were supplied: stability signals available at application time.",
        ("DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
         "DAYS_LAST_PHONE_CHANGE"),
    ),
    "region_and_address": (
        "Region population and Home Credit's region rating, plus whether home, registration and "
        "work addresses match. Both region ratings are kept (rho 0.95): one adjusts for the city.",
        ("REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
         "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
         "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"),
    ),
    "external_credit_scores": (
        "Normalised scores from external credit data sources: the strongest predictors in the "
        "table. EXT_SOURCE_1 is 56% missing and EXT_SOURCE_3 20%; both are kept with indicators.",
        ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"),
    ),
    "housing": (
        "The applicant's housing type and the building statistics (one _AVG value per statistic, "
        "plus the descriptive _MODE columns that have no _AVG twin). About half of applicants have "
        "no building data, and that missingness itself raises the default rate (9.1% vs 7.0%).",
        ("NAME_HOUSING_TYPE",
         "APARTMENTS_AVG", "BASEMENTAREA_AVG", "YEARS_BEGINEXPLUATATION_AVG", "YEARS_BUILD_AVG",
         "COMMONAREA_AVG", "ELEVATORS_AVG", "ENTRANCES_AVG", "FLOORSMAX_AVG", "FLOORSMIN_AVG",
         "LANDAREA_AVG", "LIVINGAPARTMENTS_AVG", "LIVINGAREA_AVG", "NONLIVINGAPARTMENTS_AVG",
         "NONLIVINGAREA_AVG", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "TOTALAREA_MODE",
         "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"),
    ),
    "social_circle": (
        "How many people in the applicant's social surroundings were observed 30/60 days past due "
        "before the application. DEF_60 is kept beside DEF_30 (they are not near-duplicates).",
        ("OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"),
    ),
    "application_process": (
        "When the application was started and which documents were supplied. Document flags are "
        "kept when at least 0.18% of applicants supplied them.",
        ("WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
         "FLAG_DOCUMENT_3", "FLAG_DOCUMENT_5", "FLAG_DOCUMENT_6", "FLAG_DOCUMENT_8",
         "FLAG_DOCUMENT_9", "FLAG_DOCUMENT_11", "FLAG_DOCUMENT_13", "FLAG_DOCUMENT_14",
         "FLAG_DOCUMENT_16", "FLAG_DOCUMENT_18"),
    ),
    "credit_bureau_enquiries": (
        "Number of credit-bureau enquiries about the applicant in the hour/day/week/month/quarter/"
        "year before the application. 13.5% missing, and missing applicants default more "
        "(10.6% vs 7.7%), so all six are kept with indicators.",
        ("AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY", "AMT_REQ_CREDIT_BUREAU_WEEK",
         "AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR"),
    ),
}

# ---------------------------------------------------------------- excluded (40)
_HOUSING_STATISTICS = (
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD", "COMMONAREA",
    "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN", "LANDAREA", "LIVINGAPARTMENTS",
    "LIVINGAREA", "NONLIVINGAPARTMENTS", "NONLIVINGAREA",
)
# Applicants (of 307,511 in the full table) whose flag takes its rarer value.
_RARE_FLAG_COUNTS = {
    "FLAG_MOBIL": 1, "FLAG_DOCUMENT_2": 13, "FLAG_DOCUMENT_4": 25, "FLAG_DOCUMENT_7": 59,
    "FLAG_DOCUMENT_10": 7, "FLAG_DOCUMENT_12": 2, "FLAG_DOCUMENT_15": 372,
    "FLAG_DOCUMENT_17": 82, "FLAG_DOCUMENT_19": 183, "FLAG_DOCUMENT_20": 156,
    "FLAG_DOCUMENT_21": 103,
}

EXCLUDED_FEATURES: dict[str, str] = {
    **{
        f"{stat}_{stat_kind}": (
            f"Redundant: near-duplicate of {stat}_AVG (same building statistic summarised as a "
            f"{'mode' if stat_kind == 'MODE' else 'median'}; |Spearman rho| ~ 1 on training rows). "
            f"{stat}_AVG is kept."
        )
        for stat_kind in ("MODE", "MEDI")
        for stat in _HOUSING_STATISTICS
    },
    "OBS_60_CNT_SOCIAL_CIRCLE": (
        "Redundant: Spearman rho = 0.997 with OBS_30_CNT_SOCIAL_CIRCLE, which is kept."
    ),
    **{
        name: (
            f"Near-constant: takes its rarer value for only {count} of 307,511 applicants "
            f"({100 * count / 307_511:.3f}%), too rare to learn from."
        )
        for name, count in _RARE_FLAG_COUNTS.items()
    },
}

SELECTED_FEATURES: tuple[str, ...] = tuple(
    feature for _, features in SELECTION_GROUPS.values() for feature in features
)
N_ORIGINAL_FEATURES = 120
N_SELECTED_FEATURES = 80
ID_AND_TARGET = ("SK_ID_CURR", "TARGET")


# Checks the fixed selection is internally consistent and matches the given table's columns.
# Raises ValueError naming the problem; called before any row is used for modelling.
def validate_selection(columns: list[str] | pd.Index) -> None:
    """Raise unless the 80/40 split is consistent with ``columns``.

    Every selected feature must exist, no column may be both selected and
    excluded, and every input column must be either selected or excluded, so no
    feature is silently added or dropped. ``SK_ID_CURR`` and ``TARGET`` are never
    model inputs.
    """
    selected, excluded = set(SELECTED_FEATURES), set(EXCLUDED_FEATURES)
    problems: list[str] = []
    if len(SELECTED_FEATURES) != N_SELECTED_FEATURES or len(selected) != N_SELECTED_FEATURES:
        problems.append(f"expected {N_SELECTED_FEATURES} unique selected features, got {len(selected)}")
    if len(excluded) != N_ORIGINAL_FEATURES - N_SELECTED_FEATURES:
        problems.append(f"expected {N_ORIGINAL_FEATURES - N_SELECTED_FEATURES} excluded features, got {len(excluded)}")
    if selected & excluded:
        problems.append(f"features both selected and excluded: {sorted(selected & excluded)}")
    if selected & set(ID_AND_TARGET):
        problems.append("SK_ID_CURR/TARGET must not be model features")
    available = set(columns)
    missing = sorted(selected - available)
    if missing:
        problems.append(f"selected features missing from the data: {missing}")
    unaccounted = sorted(available - selected - excluded - set(ID_AND_TARGET))
    if unaccounted:
        problems.append(f"columns neither selected nor excluded: {unaccounted}")
    if problems:
        raise ValueError("Invalid feature selection: " + "; ".join(problems))


# Keeps only SK_ID_CURR, TARGET and the 80 selected features, in that order.
# The same columns are used for every model; nothing here looks at the target values.
def select_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return ``data`` restricted to the ID, target and the 80 selected features."""
    validate_selection(data.columns)
    keep = [column for column in ID_AND_TARGET if column in data.columns]
    return data[[*keep, *SELECTED_FEATURES]].copy()


# Builds the content of data/processed/selected_features.json: lists, groups, reasons, descriptions.
# Descriptions come from HomeCredit_columns_description.csv when that file is present.
def selection_report(description_path: Path | None = None) -> dict[str, object]:
    """Describe the selection for selected_features.json and the preprocessing metadata."""
    descriptions: dict[str, str] = {}
    if description_path is not None and description_path.exists():
        table = pd.read_csv(description_path, encoding="latin1")
        table = table[table["Table"].astype(str).str.contains("application", case=False)]
        descriptions = {str(row): str(text) for row, text in zip(table["Row"], table["Description"])}
    return {
        "original_feature_count": N_ORIGINAL_FEATURES,
        "selected_feature_count": len(SELECTED_FEATURES),
        "excluded_feature_count": len(EXCLUDED_FEATURES),
        "selected_features": list(SELECTED_FEATURES),
        "selection_groups": {
            group: {"reason": reason, "features": list(features)}
            for group, (reason, features) in SELECTION_GROUPS.items()
        },
        "excluded_features": dict(EXCLUDED_FEATURES),
        "exclusion_rules": [
            "Exact redundancy: housing _MODE/_MEDI copies of an _AVG statistic, and "
            "OBS_60_CNT_SOCIAL_CIRCLE (29 features).",
            "Near-constant binary flags: the 11 rarest, each set for at most 0.121% of "
            "applicants (11 features).",
        ],
        "not_used_for_selection": "Held-out test labels and test-set model performance.",
        "leakage_review": (
            "All application_train.csv columns are recorded at application time; no repayment, "
            "recovery or collection columns exist in this table, so none were excluded for leakage."
        ),
        "descriptions": {
            feature: descriptions.get(feature, "")
            for feature in (*SELECTED_FEATURES, *EXCLUDED_FEATURES)
        },
    }
