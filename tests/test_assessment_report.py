"""Applicant assessment report (app/assessment_report.py)."""

import html
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from assessment_report import LIMITATIONS, AssessmentReport, to_csv, to_html  # noqa: E402

CONTRIBUTIONS = pd.DataFrame({
    "feature": ["EXT_SOURCE_2", "AMT_CREDIT", "<script>alert(1)</script>"],
    "applicant_value": ["0.3", "500000", "x"],
    "contribution": [0.42, -0.11, 0.01],
    "direction": ["raises risk", "lowers risk", "raises risk"],
    "description": ["", "", ""],
})
WHEN = datetime(2026, 11, 27, 14, 5, tzinfo=timezone.utc)


def make(**overrides):
    values = dict(model_label="XGBoost", score=0.6123, classification="High risk (flagged)", flagged=True,
                  assessed_at=WHEN, model_metrics={"roc_auc": 0.758, "pr_auc": 0.2467},
                  contributions=CONTRIBUTIONS, contribution_scale="log-odds",
                  inputs={"AMT_CREDIT": 500000, "CODE_GENDER": "M"}, n_provided=2, n_features=120)
    values.update(overrides)
    return AssessmentReport(**values)


def test_html_contains_required_sections():
    page = to_html(make())
    for text in ("XGBoost", "0.612", "High risk (flagged)", "2026-11-27 14:05 UTC", "ROC-AUC", "0.7580",
                 "EXT_SOURCE_2", "+0.4200", "Top contributing features", "Limitations", "2 of 120"):
        assert text in page
    assert all(html.escape(limitation.split(".")[0]) in page for limitation in LIMITATIONS)
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_inputs_only_when_opted_in():
    assert "Applicant inputs" in to_html(make())
    page = to_html(make(inputs=None))
    assert "Applicant inputs" not in page and "CODE_GENDER" not in page
    assert "applicant_input" not in to_csv(make(inputs=None))


def test_unavailable_explanation_is_stated():
    page = to_html(make(contributions=None, explanation_note="This is a PCA model"))
    assert "This is a PCA model" in page and "+0.4200" not in page


def test_csv_round_trip():
    table = pd.read_csv(io.StringIO(to_csv(make())))
    assert list(table.columns) == ["section", "item", "value"]
    summary = table[table["section"] == "summary"].set_index("item")["value"]
    assert summary["model"] == "XGBoost"
    assert float(summary["default_risk_score"]) == 0.6123
    assert summary["risk_classification"] == "High risk (flagged)"
    assert summary["assessment_date"] == "2026-11-27 14:05 UTC"
    assert (table["section"] == "limitation").sum() == len(LIMITATIONS)
    assert (table["section"] == "contribution (log-odds)").sum() == 3
