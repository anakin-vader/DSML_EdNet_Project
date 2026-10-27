"""Regression tests for the final release polish: "N/A" instead of "nan" for unavailable metrics, no stray "trace 0" legend entry,
and an explicit failure (not an AttributeError) when the verifier's synthetic students produce no features."""
from __future__ import annotations

import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ednet_risk.app_support import charts, theme
from ednet_risk.app_support.inference import synthetic_student
from ednet_risk.config import PROJECT_ROOT
from ednet_risk.pipeline import verify_release as vr

APP = PROJECT_ROOT / "app"
BASELINES = ("Recency baseline", "Low recent activity", "Always predict inactive", "Majority class")


# ------------------------------------------------------------------------------------------------ 1. N/A instead of nan
@pytest.mark.parametrize("v", [None, float("nan"), np.nan, np.float64("nan")])
def test_unavailable_metric_is_na(v):
    assert theme.fmt_metric(v) == "N/A"


@pytest.mark.parametrize("v, want", [(0.1771234, "0.177"), (0.0, "0.000"), (np.float64(0.75), "0.750"), (1, "1.000")])
def test_real_metrics_keep_their_value_and_precision(v, want):
    assert theme.fmt_metric(v) == want
    assert theme.fmt_metric(v, 2) == f"{float(v):.2f}"


def _models_page(**kw):
    at = AppTest.from_file(str(APP / "views" / "models.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _cells(df):
    return [str(x) for x in df.to_numpy().ravel()]


def test_models_table_never_prints_nan_or_none_and_baselines_show_na():
    at = _models_page()
    for view in ("Held-out test (final)", "Validation (used to pick settings)"):
        at.segmented_control[0].set_value(view).run()
        assert not at.exception
        table = at.dataframe[0].value
        assert not [c for c in _cells(table) if c.lower() in ("nan", "none", "<na>")], view
        rec = table[table["Model"].str.startswith("Recency")].iloc[0]
        assert rec["Brier"] == "N/A" and rec["ECE"] == "N/A", view
        assert rec["PR-AUC"] != "N/A", view                                    # only the inapplicable metrics change
    # the 72-feature reference rows are probability models: real numbers, never N/A
    at.segmented_control[0].set_value("Held-out test (final)").run()
    at.toggle[0].set_value(True).run()
    table = at.dataframe[0].value
    ref = table[table["Model"].str.contains("REFERENCE")]
    assert len(ref) == 3 and (ref["Brier"] != "N/A").all() and (ref["ECE"] != "N/A").all()


def test_models_table_probability_models_show_the_saved_brier_and_ece():
    """The saved test report is the source; the display only formats it."""
    saved = json.loads((PROJECT_ROOT / "reports" / "phase5_test" / "metrics.json").read_text(encoding="utf-8"))["results"]
    table = _models_page().dataframe[0].value
    for label, key in (("HistGradientBoosting", "hist_gb"), ("Random Forest", "random_forest"), ("Logistic Regression", "logreg")):
        row = table[table["Model"].str.contains(label)].iloc[0]
        assert row["Brier"] == f"{saved[key]['brier']:.3f}" and row["ECE"] == f"{saved[key]['ece']:.3f}"
        assert row["PR-AUC"] == f"{saved[key]['pr_auc']:.3f}"
    for key in ("recency", "low_recent_activity", "always_predict_inactive", "majority_class_predict_active"):
        assert saved[key].get("brier") is None and saved[key].get("ece") is None           # N/A is genuinely "not applicable", not hidden data


# ------------------------------------------------------------------------------------------------ 2. no "trace 0" legend entry
ROWS = {"hist_gb": {"pr_auc": 0.75}, "random_forest": {"pr_auc": 0.747}, "logreg": {"pr_auc": 0.728}, "recency": {"pr_auc": 0.681}}


def test_pr_auc_chart_legend_has_only_the_no_skill_entry_and_keeps_every_value():
    order = list(ROWS)
    fig = charts.metric_bars(ROWS, "pr_auc", order, "PR-AUC", floor=0.455)
    legend = [t.name for t in fig.data if t.showlegend is not False]
    assert legend == ["No-skill level (prevalence 0.455)"], legend
    assert fig.layout.showlegend is True
    assert not [t for t in fig.data if t.showlegend is not False and not t.name]           # nothing Plotly would label "trace N"
    bar = fig.data[0]
    assert list(bar.y) == [ROWS[k]["pr_auc"] for k in order] and len(bar.x) == 4 and bar.text == ("0.750", "0.747", "0.728", "0.681")
    assert list(fig.data[1].y) == [0.455] * 4


def test_chart_without_a_floor_has_no_legend():
    fig = charts.metric_bars(ROWS, "pr_auc", list(ROWS), "PR-AUC")
    assert len(fig.data) == 1 and not fig.layout.showlegend and list(fig.data[0].y) == [r["pr_auc"] for r in ROWS.values()]


def test_the_models_page_figures_have_no_unnamed_legend_entries():
    """Every plotted trace that appears in a legend must be named (otherwise Plotly shows "trace 0")."""
    import plotly.graph_objects as go
    at = _models_page()
    figs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    assert figs
    for spec in figs:
        fig = go.Figure(spec)
        if fig.layout.showlegend:
            assert all(t.name for t in fig.data if t.showlegend is not False), [t.name for t in fig.data]


# ------------------------------------------------------------------------------------------------ 3. verifier: ineligible student
class _Prep:
    def __init__(self, features, eligible=True, reasons=()):
        self.features, self.eligible, self.reasons = features, eligible, list(reasons)


def test_ineligible_synthetic_student_fails_the_check_with_an_explanation(monkeypatch):
    monkeypatch.setattr(vr, "synthetic_student", lambda profile, seed: synthetic_student(profile, seed).head(3))
    chk = vr.check_feature_path(PROJECT_ROOT)
    assert chk.status == vr.FAIL and "no features computed" in chk.detail and "Only 3 event" in chk.detail


def test_a_variant_without_features_fails_the_check_instead_of_raising_attribute_error(monkeypatch):
    real, calls = vr.prepare, []

    def flaky(df, frozen, window_complete=True):
        calls.append(1)
        return real(df, frozen, window_complete) if len(calls) % 3 == 1 else _Prep(None, False, ["no learning events"])   # variants come back empty

    monkeypatch.setattr(vr, "prepare", flaky)
    chk = vr.check_feature_path(PROJECT_ROOT)
    assert chk.status == vr.FAIL and "shuffled with duplicates: no features computed (no learning events)" in chk.detail
    assert "with payment events: no features computed" in chk.detail and "AttributeError" not in chk.detail


def test_an_exception_in_the_feature_path_is_reported_as_a_failed_check(monkeypatch):
    def boom(*a, **k):
        raise ValueError("the feature code no longer produces the frozen feature(s): ['n_events']")

    monkeypatch.setattr(vr, "prepare", boom)
    chk = vr.check_feature_path(PROJECT_ROOT)
    assert chk.status == vr.FAIL and "feature path raised ValueError" in chk.detail and "n_events" in chk.detail


def test_the_healthy_feature_path_still_passes():
    chk = vr.check_feature_path(PROJECT_ROOT)
    assert chk.status == vr.PASS, chk.detail
