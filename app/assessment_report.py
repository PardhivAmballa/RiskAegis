"""Downloadable single-applicant assessment report (HTML and CSV).

Pure functions: everything in the report comes from the caller (the actual
prediction, its local explanation if one was produced, and the model's row in
reports/model_comparison.csv). Applicant field values are included only when
the user opts in.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

LIMITATIONS = [
    "The Default Risk Score is an uncalibrated model score from a class-weighted model. It ranks "
    "applicants by relative risk and is not a probability of default.",
    "The classification flags scores at or above the model's decision threshold (chosen by 5-fold "
    "cross-validation on the training data), the same rule behind the "
    "reported test-set recall and precision.",
    "TARGET = 1 in the training data means payment difficulties on early instalments, not necessarily "
    "a confirmed default or charge-off.",
    "Fields that were not provided were imputed by the saved training pipeline (training medians, missing "
    "indicators, explicit missing category). Assessments with few inputs are dominated by these defaults.",
    "Feature contributions describe how this model reached its score. They are not causal effects and "
    "not a fairness assessment.",
    "This assessment supports, and does not replace, a credit officer's decision.",
]

METRIC_LABELS = {
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall (default class)",
    "precision": "Precision (default class)", "f1": "F1 (default class)", "accuracy": "Accuracy",
}


@dataclass
class AssessmentReport:
    model_label: str
    score: float
    classification: str
    flagged: bool
    assessed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    model_metrics: dict[str, float] | None = None
    contributions: pd.DataFrame | None = None  # feature, applicant_value, contribution, direction
    contribution_scale: str | None = None
    explanation_note: str | None = None
    inputs: dict[str, Any] | None = None  # only when the user opted in
    n_provided: int | None = None
    n_features: int | None = None
    top_n: int = 10

    # Returns the assessment date and time as text, in UTC.
    # Printed at the top of the HTML and CSV reports.
    @property
    def timestamp(self) -> str:
        return self.assessed_at.strftime("%Y-%m-%d %H:%M UTC")

    # Returns the top N feature contributions, or None if no explanation was produced.
    # Keeps the report short while still showing the most important factors.
    def top_contributions(self) -> pd.DataFrame | None:
        if self.contributions is None or self.contributions.empty:
            return None
        return self.contributions.head(self.top_n)


# Builds the assessment report as CSV text with section, item and value columns.
# Includes score, metrics, contributions, optional inputs and limitations.
def to_csv(report: AssessmentReport) -> str:
    """Flat section/item/value CSV."""
    rows: list[tuple[str, str, str]] = [
        ("summary", "assessment_date", report.timestamp),
        ("summary", "model", report.model_label),
        ("summary", "default_risk_score", f"{report.score:.6f}"),
        ("summary", "risk_classification", report.classification),
    ]
    if report.n_provided is not None and report.n_features is not None:
        rows.append(("summary", "fields_provided", f"{report.n_provided} of {report.n_features}"))
    for key, value in (report.model_metrics or {}).items():
        rows.append(("model_test_metrics", METRIC_LABELS.get(key, key), f"{value:.6f}"))
    top = report.top_contributions()
    if top is not None:
        for _, r in top.iterrows():
            rows.append((f"contribution ({report.contribution_scale})", r["feature"],
                         f"{r['contribution']:+.6f} [{r['direction']}; value: {r['applicant_value']}]"))
    elif report.explanation_note:
        rows.append(("contribution", "unavailable", report.explanation_note))
    for key, value in (report.inputs or {}).items():
        rows.append(("applicant_input", key, str(value)))
    for i, text in enumerate(LIMITATIONS, start=1):
        rows.append(("limitation", str(i), text))
    return pd.DataFrame(rows, columns=["section", "item", "value"]).to_csv(index=False)


# Builds the assessment report as a self-contained, printable HTML page.
# Every value is HTML-escaped so text in the data cannot break or inject into the page.
def to_html(report: AssessmentReport) -> str:
    """Self-contained, printable HTML; all values are HTML-escaped."""
    e = html.escape
    badge_class = "high" if report.flagged else "low"

    metrics_html = ""
    if report.model_metrics:
        cells = "".join(
            f"<tr><td>{e(METRIC_LABELS.get(k, k))}</td><td class='num'>{v:.4f}</td></tr>"
            for k, v in report.model_metrics.items()
        )
        metrics_html = (f"<h2>Model test-set performance</h2><table><tr><th>Metric</th><th>Value</th></tr>"
                        f"{cells}</table><p class='note'>Held-out test set, model's cross-validation-selected threshold.</p>")

    top = report.top_contributions()
    if top is not None:
        rows = "".join(
            f"<tr><td>{e(str(r['feature']))}</td><td>{e(str(r['applicant_value']))}</td>"
            f"<td class='num {'up' if r['contribution'] >= 0 else 'down'}'>{r['contribution']:+.4f}</td>"
            f"<td>{e(str(r['direction']))}</td></tr>"
            for _, r in top.iterrows()
        )
        contrib_html = (
            f"<h2>Top contributing features</h2><p class='note'>Exact Tree SHAP contributions on the "
            f"{e(report.contribution_scale or '')} scale; one-hot levels and missing-value indicators are summed "
            f"into their application field.</p><table><tr><th>Feature</th><th>Applicant value</th>"
            f"<th>Contribution</th><th>Effect</th></tr>{rows}</table>"
        )
    else:
        contrib_html = ("<h2>Top contributing features</h2><p class='note'>"
                        f"{e(report.explanation_note or 'No local explanation available for this model.')}</p>")

    inputs_html = ""
    if report.inputs:
        rows = "".join(f"<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in report.inputs.items())
        inputs_html = f"<h2>Applicant inputs</h2><table><tr><th>Field</th><th>Value</th></tr>{rows}</table>"

    provided = ""
    if report.n_provided is not None and report.n_features is not None:
        provided = (f"<p class='note'>{report.n_provided} of {report.n_features} application fields were provided; "
                    "the rest were imputed by the saved training pipeline.</p>")
    limitations = "".join(f"<li>{e(t)}</li>" for t in LIMITATIONS)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RiskAegis applicant assessment</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; color: #0f172a;
       max-width: 820px; margin: 2rem auto; padding: 0 1.2rem; line-height: 1.5; }}
header {{ background: #0f2747; color: #fff; border-radius: 12px; padding: 1.2rem 1.5rem; }}
header h1 {{ margin: 0; font-size: 1.45rem; }} header p {{ margin: .3rem 0 0; color: #dbeafe; }}
h2 {{ color: #0f2747; font-size: 1.1rem; margin-top: 1.8rem; border-bottom: 1px solid #e2e8f0; padding-bottom: .3rem; }}
.cards {{ display: flex; gap: 1rem; margin-top: 1.2rem; flex-wrap: wrap; }}
.card {{ flex: 1 1 200px; border: 1px solid #e2e8f0; border-radius: 10px; padding: .8rem 1rem; }}
.card .label {{ color: #64748b; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }}
.card .value {{ font-size: 1.5rem; font-weight: 700; color: #0f2747; }}
.badge {{ display: inline-block; padding: .3rem .8rem; border-radius: 999px; font-weight: 700; }}
.badge.high {{ background: #fee2e2; color: #b91c1c; }} .badge.low {{ background: #dcfce7; color: #166534; }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem; }}
th, td {{ text-align: left; padding: .4rem .5rem; border-bottom: 1px solid #e2e8f0; }}
th {{ background: #f1f5f9; }} td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
td.up {{ color: #b91c1c; }} td.down {{ color: #166534; }}
.note {{ color: #64748b; font-size: .88rem; }}
</style></head><body>
<header><h1>RiskAegis — Applicant Risk Assessment</h1><p>Assessed {e(report.timestamp)}</p></header>
<div class="cards">
  <div class="card"><div class="label">Model</div><div class="value" style="font-size:1.1rem">{e(report.model_label)}</div></div>
  <div class="card"><div class="label">Default Risk Score</div><div class="value">{report.score:.3f}</div></div>
  <div class="card"><div class="label">Risk classification</div><div style="margin-top:.4rem">
    <span class="badge {badge_class}">{e(report.classification)}</span></div></div>
</div>
{provided}
{contrib_html}
{metrics_html}
{inputs_html}
<h2>Limitations</h2><ul>{limitations}</ul>
</body></html>
"""
