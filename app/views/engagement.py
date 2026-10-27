import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ednet_risk.app_support import charts, theme  # noqa: E402
from ednet_risk.app_support.loaders import need, overview, report  # noqa: E402
from ednet_risk.app_support.reports import primary_grid_row  # noqa: E402

theme.setup("Student Engagement Analytics", "📊")
o, agg, grid, ver = need(overview), need(report, "aggregates"), need(report, "cohort_grid"), need(report, "verification")
pop, coh = agg["population"], agg["primary_cohort_train"]

theme.hero("Student Engagement Analytics", "How students use the platform, who qualifies for the modelling cohort, and which early "
           "behaviours go with future inactivity. Every chart is computed from the processed EdNet-KT4 data.", "DESCRIPTIVE ANALYSIS")
theme.badges("real")

t1, t2, t3 = st.tabs(["All students", "Eligibility & cohorts", "Primary cohort behaviour"])

with t1:
    c1, c2, c3 = st.columns(3)
    with c1:
        theme.kpi("Median events per student", f"{pop['median_events']:.0f}", f"half of students log {pop['median_events']:.0f} events or fewer")
    with c2:
        theme.kpi("Median activity span", f"{pop['median_span_minutes']:.0f} min", "first to last event")
    with c3:
        theme.kpi("Active on a single day", theme.pct(pop["share_single_calendar_day"]), "of all students (UTC calendar day)")
    theme.callout("Most students try the service once and leave: engagement is extremely heavy-tailed. This is why a model trained on all students "
                  "would mostly learn 'one-session visitors never return', and why the primary cohort asks for a second active day.", "info")
    a, b = st.columns(2)
    with a:
        theme.section("Learning frequency", "Events logged per student")
        st.plotly_chart(charts.bars([x["bin"] for x in pop["events_per_student"]], [x["count"] for x in pop["events_per_student"]],
                                    xtitle="Events per student", customdata=[x["share"] for x in pop["events_per_student"]],
                                    hover="%{x} events<br>%{y:,} students (%{customdata:.1%})"), width="stretch", config={"displayModeBar": False})
    with b:
        theme.section("Activity duration", "Time from a student's first to last event")
        st.plotly_chart(charts.bars([x["bin"] for x in pop["activity_span"]], [x["count"] for x in pop["activity_span"]], color=theme.ORANGE,
                                    xtitle="First-to-last event", customdata=[x["share"] for x in pop["activity_span"]],
                                    hover="%{x}<br>%{y:,} students (%{customdata:.1%})"), width="stretch", config={"displayModeBar": False})
    a, b = st.columns(2)
    with a:
        theme.section("Days with activity", "Distinct UTC calendar days with at least one event")
        st.plotly_chart(charts.bars([x["bin"] for x in pop["calendar_days_with_activity"]], [x["count"] for x in pop["calendar_days_with_activity"]],
                                    color=theme.AQUA, xtitle="Calendar days with activity", customdata=[x["share"] for x in pop["calendar_days_with_activity"]],
                                    hover="%{x} day(s)<br>%{y:,} students (%{customdata:.1%})"), width="stretch", config={"displayModeBar": False})
    with b:
        theme.section("When students first appear", "New students per month (first event), as recorded")
        m = ver["clock_evidence"]["first_ts_by_month"]
        st.plotly_chart(charts.bars(list(m), list(m.values()), xtitle="Month of first event", hover="%{x}<br>%{y:,} new students"),
                        width="stretch", config={"displayModeBar": False})
        st.caption("Timestamps are shifted by the dataset authors; a shared calendar is a documented working assumption (see Fairness & Limitations).")
    with st.expander("View the numbers as a table"):
        st.dataframe(pd.DataFrame(pop["events_per_student"]).rename(columns={"bin": "events per student", "count": "students", "share": "share"}),
                     hide_index=True, width="stretch")

with t2:
    p = primary_grid_row(grid)
    theme.section("Eligibility funnel (K = 7 days, H = 30 days)", "Who is in the primary cohort, and why everyone else is excluded.")
    st.plotly_chart(charts.funnel(o["funnel"]), width="stretch", config={"displayModeBar": False})
    f = p["funnel"]
    a, b, c, d = st.columns(4)
    with a:
        theme.kpi("< 5 events in week 1", theme.fmt_int(f["excluded_min_events"]), "too little activity to describe")
    with b:
        theme.kpi("Single active day", theme.fmt_int(f["excluded_single_active_day"]), "one session, no return in week 1")
    with c:
        theme.kpi("No 30-day follow-up", theme.fmt_int(f["excluded_insufficient_followup"]), "data ends before the horizon (right-censored)")
    with d:
        theme.kpi("Eligible", theme.fmt_int(f["eligible"]), f"{theme.pct(f['eligible'] / f['users_with_events'])} of all students", accent=True)
    theme.section("Observation window and horizon: the analysis grid",
                  "Chosen on descriptive grounds (balance, label validity, size), never on model scores. The recency column is the simple baseline's ROC-AUC.")
    rows = []
    for c_ in grid["configs"]:
        rows.append({"Window K (days)": c_["K"], "Horizon H (days)": c_["H"],
                     "Cohort": "≥ 2 active days (primary family)" if c_["cohort"] == "two_active_days" else "all with ≥ 5 events (secondary)",
                     "Eligible students": c_["funnel"]["eligible"], "Future-inactive": c_["pct_future_inactive"] / 100,
                     "Inactive who return later": c_["reactivation_after_horizon_pct"] / 100, "Recency ROC-AUC": c_["baselines"]["recency_days"]["roc_auc"]})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Eligible students": st.column_config.NumberColumn(format="%d"), "Future-inactive": st.column_config.NumberColumn(format="percent"),
        "Inactive who return later": st.column_config.NumberColumn(format="percent"), "Recency ROC-AUC": st.column_config.NumberColumn(format="%.3f")})
    theme.callout(f"<b>Locked choice: K = 7, H = 30, ≥ 5 events, ≥ 2 active days.</b> It gives {theme.fmt_int(f['eligible'])} students with a near-balanced "
                  f"target ({theme.pct(p['pct_future_inactive'] / 100)} inactive), keeps the task early (one week), and a 30-day horizon cuts the share of "
                  f"'inactive' students who simply return later from {primary_grid_row(grid, K=7, H=14)['reactivation_after_horizon_pct']:.1f}% (H = 14) "
                  f"to {p['reactivation_after_horizon_pct']:.1f}%.", "info")

with t3:
    theme.badges("real")
    st.caption(f"Primary cohort, **training split only** ({theme.fmt_int(coh['students'])} students) — descriptive; no validation or test label is described here.")
    a, b = st.columns(2)
    with a:
        theme.section("Inactivity by active days", "More active days in week 1 → much lower risk")
        st.plotly_chart(charts.rate_bars(coh["inactive_by_active_days"], "Active days in the first 7 days"), width="stretch", config={"displayModeBar": False})
    with b:
        theme.section("Inactivity by recency", "The longer since the last event at day 7, the higher the risk")
        st.plotly_chart(charts.rate_bars(coh["inactive_by_recency"], "Time since the last event (at the end of day 7)"), width="stretch", config={"displayModeBar": False})
    a, b = st.columns(2)
    with a:
        theme.section("Inactivity by volume of activity")
        st.plotly_chart(charts.rate_bars(coh["inactive_by_events"], "Events in the first 7 days"), width="stretch", config={"displayModeBar": False})
    with b:
        theme.section("Inactivity by number of sessions")
        st.plotly_chart(charts.rate_bars(coh["inactive_by_sessions"], "Sessions (30-minute gap rule)"), width="stretch", config={"displayModeBar": False})
    theme.section("Recency distribution by outcome")
    rd = coh["recency_distribution"]
    st.plotly_chart(charts.distribution(rd["edges_days"], rd["active"], rd["inactive"]), width="stretch", config={"displayModeBar": False})
    theme.section("Typical behaviour of the two groups", "Median and inter-quartile range (25th–75th percentile).")
    labels = {"n_events": "Events in week 1", "n_active_days": "Active days", "n_sessions": "Sessions", "active_minutes": "Active minutes",
              "recency_days": "Days since last event", "n_distinct_items": "Distinct items", "max_intersession_gap_hours": "Longest gap between sessions (h)",
              "share_item_question": "Share of events on questions", "submit_per_enter": "Submits per enter"}
    rows = []
    for k, v in coh["feature_quantiles_by_class"].items():
        s0, s1 = v["still_active"], v["future_inactive"]
        rows.append({"Behaviour": labels[k], "Still active: median": s0["0.5"], "Still active: IQR": f"{s0['0.25']:.2f} – {s0['0.75']:.2f}",
                     "Future-inactive: median": s1["0.5"], "Future-inactive: IQR": f"{s1['0.25']:.2f} – {s1['0.75']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Still active: median": st.column_config.NumberColumn(format="%.2f"), "Future-inactive: median": st.column_config.NumberColumn(format="%.2f")})
    theme.callout("These are associations in historical data, not causes. Students who will go quiet already look quieter in week 1 — which is what the "
                  "models exploit — but nothing here says an intervention would change the outcome.", "warn")
