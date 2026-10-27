import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import streamlit as st  # noqa: E402

from ednet_risk.app_support import charts, theme  # noqa: E402
from ednet_risk.app_support.loaders import need, overview, report  # noqa: E402

theme.setup("Overview", "🏠")
o = need(overview)
test = need(report, "test")
agg = need(report, "aggregates")

theme.hero("Early Student Disengagement Risk Prediction",
           "Can a student's first week of activity tell us who is likely to go quiet for the next 30 days? "
           "A data-science and machine-learning study on the EdNet-KT4 learning logs.", "DS & ML END-SEMESTER PROJECT · EdNet-KT4")

c1, c2, c3, c4 = st.columns(4)
with c1:
    theme.kpi("Students analysed", theme.fmt_int(o["students"]), "every EdNet-KT4 student file")
with c2:
    theme.kpi("Learning interactions", f"{o['events'] / 1e6:.1f} M", f"{theme.fmt_int(o['events'])} logged events")
with c3:
    theme.kpi("Primary cohort", theme.fmt_int(o["primary"]), "engaged during their first week", accent=True)
with c4:
    theme.kpi("Future-inactive", theme.pct(o["prevalence"]), f"{theme.fmt_int(o['positives'])} of {theme.fmt_int(o['primary'])} students")

left, right = st.columns([3, 2], gap="large")
with left:
    theme.section("From 298 thousand students to the modelling cohort",
                  "Each step uses only what is known by the end of the student's first 7 days (plus follow-up to build the label).")
    theme.badges("real")
    st.plotly_chart(charts.funnel(o["funnel"]), width="stretch", config={"displayModeBar": False})
    theme.section("Class balance in the primary cohort")
    st.plotly_chart(charts.class_split(o["positives"], o["negatives"]), width="stretch", config={"displayModeBar": False})
    st.caption("The classes are close to balanced, so accuracy is meaningful here, but PR-AUC and F1 are the headline metrics. "
               f"In the wider cohort without the 'two active days' rule {theme.pct(o['secondary_prevalence'])} are inactive, which makes "
               f"prediction trivial (always saying 'inactive' already scores F1 {2 * o['secondary_prevalence'] / (1 + o['secondary_prevalence']):.2f}); "
               "that cohort is kept only as a secondary comparison.")
with right:
    theme.section("The dataset")
    first, last = o["first_event_range"]
    theme.card("EdNet-KT4", f"""<p>Large-scale interaction logs of an AI-tutoring service for English test preparation, released for research by its
    operator (CC&nbsp;BY-NC&nbsp;4.0). KT4 is the most detailed level: every click-level event with its action type, source,
    platform and timestamp.</p><ul>
    <li><b>{theme.fmt_int(o['students'])}</b> students, <b>{theme.fmt_int(o['events'])}</b> events, {o['action_types']} action types</li>
    <li>New students first appear from <b>{first}</b> to <b>{last}</b></li>
    <li>{theme.fmt_int(o['duplicates'])} exact-duplicate rows ({theme.pct(o['duplicates'] / o['events'], 2)}) removed before modelling</li>
    <li>Streamed from the ZIP; the archive is never extracted or redistributed</li></ul>""")
    theme.section("Future inactivity is not dropout")
    theme.card("What the model predicts", f"""<p><b>Target:</b> the student produces <b>no learning event at all</b> in the 30 days after their
    first 7 days (anchor = first event + 7 days).</p>
    <p><b>Not claimed:</b> that the student dropped out or failed. EdNet has no dropout labels, and
    {o['reactivation']:.1f}% of the students labelled future-inactive do come back after the 30-day window.</p>""")

theme.section("How the study works")
frozen = need(report, "frozen_final")
theme.pipeline([("1 · Stream", f"{o['events'] / 1e6:.0f} M events read straight from the ZIP"), ("2 · Cohort & label", "K = 7 d, H = 30 d, ≥ 5 events, ≥ 2 active days"),
                ("3 · Features", f"{frozen['n_features']} payment-free behavioural features, window-only"), ("4 · Models", "Logistic Regression, Random Forest, HistGradientBoosting"),
                ("5 · Frozen test", "thresholds fixed on validation; test evaluated once")])

theme.section("Headline result")
theme.badges("test", "frozen")
r = test["results"]
a, b, c = st.columns(3)
with a:
    theme.kpi("Primary model PR-AUC", f"{r['hist_gb']['pr_auc']:.3f}", "payment-free HistGradientBoosting", accent=True)
with b:
    theme.kpi("Recency baseline PR-AUC", f"{r['recency']['pr_auc']:.3f}", "days since the last event")
with c:
    d = test["paired_bootstrap"]["payment_free_models_vs_recency"]["vs_reference"]["hist_gb"]["pr_auc"]
    theme.kpi("Improvement", f"{d['mean_delta']:+.3f}", f"95% interval [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
theme.callout("Machine learning beats the simple recency rule, but the gain is <b>modest</b> (F1 "
              f"{r['hist_gb']['f1']:.3f} vs {r['recency']['f1']:.3f}). The model's value is a better <i>ranking</i> of who is at risk, not a different "
              "decision for most students. See <b>Model Comparison</b> for the full evidence.", "info")

theme.section("Why early activity matters", "Share of primary-cohort students (training split) who go inactive, by number of active days in their first week.")
theme.badges("real")
st.plotly_chart(charts.rate_bars(agg["primary_cohort_train"]["inactive_by_active_days"], "Active days in the first 7 days"), width="stretch",
                config={"displayModeBar": False})
