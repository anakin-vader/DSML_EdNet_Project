import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ednet_risk.app_support import charts, theme  # noqa: E402
from ednet_risk.app_support.inference import (MODEL_ORDER, SYNTHETIC_PROFILES, ModelsUnavailable, predict_all, prepare, read_upload,  # noqa: E402
                                              synthetic_student)
from ednet_risk.app_support.loaders import frozen_models, need, report  # noqa: E402
from ednet_risk.app_support.theme import MODEL_LABEL  # noqa: E402
from ednet_risk.data.schema import COLUMNS  # noqa: E402

theme.setup("Student Risk Prediction", "🎯")
try:
    models, unavailable = frozen_models(), None
except ModelsUnavailable as e:
    models, unavailable = None, e
theme.hero("Student Risk Prediction", "Upload one student's EdNet-KT4 activity file and get the frozen models' estimate of whether the student will be inactive "
           "for the 30 days after their first week.", "REAL FROZEN MODELS · RUNS LOCALLY" if models else "MODEL FILES NOT LOADED")
agg = need(report, "aggregates")

if models is None:
    e = unavailable
    theme.callout(f"<b>The trained model files are not available on this machine.</b> {theme.esc(e)}", "bad", "⛔")
    st.info("Model binaries are intentionally excluded from git. Everything else in the dashboard still works from the saved reports.")
    st.stop()
frozen = models["frozen"]
K = frozen["cohort"]["K_days"]

theme.callout(f"<b>How it works.</b> The file is turned into the same {frozen['n_features']} payment-free features used in training "
              f"(events up to <b>{K} days after the student's first event</b>), then scored by the three frozen models using their frozen thresholds. "
              "<b>Your file is processed in memory only; nothing is stored or sent anywhere.</b>", "info")

left, right = st.columns([2, 3], gap="large")
df, source_label, synthetic, complete = None, "", False, False
with left:
    tab_up, tab_demo = st.tabs(["Upload a student file", "Synthetic demonstration"])
    with tab_up:
        up = st.file_uploader("EdNet-KT4 CSV for ONE student", type=["csv"], help="Columns: " + ", ".join(COLUMNS))
        complete = st.checkbox(f"I confirm this file contains the student's complete activity for at least their first {K} days",
                               help="The model scores the state at the end of day 7. If the file stops earlier, silence would look like inactivity.")
        with st.expander("Expected format"):
            st.markdown("One row per event, with exactly this header (as in the EdNet-KT4 files):")
            st.code(",".join(COLUMNS), language="text")
            st.dataframe(pd.DataFrame([[1565000000000, "enter", "b1234", None, "sprint", None, "mobile"],
                                       [1565000012000, "respond", "q567", None, "sprint", "b", "mobile"],
                                       [1565000015500, "submit", "b1234", None, "sprint", None, "mobile"]], columns=COLUMNS), hide_index=True, width="stretch")
            st.caption("Timestamps are epoch milliseconds. Illustrative rows only.")
        if up is not None:
            source_label = up.name
            parsed = read_upload(up.getvalue())          # bytes are read for this run only and not cached or written
            for msg in parsed.errors:
                st.error(msg)
            for msg in parsed.warnings:
                st.warning(msg)
            df = parsed.df
    with tab_demo:
        theme.callout("A randomly generated activity table in the EdNet format. <b>It is not a real student</b>; use it to see how the page works.", "warn", "⚠️")
        prof = st.radio("Profile", list(SYNTHETIC_PROFILES), format_func=lambda k: SYNTHETIC_PROFILES[k][0], horizontal=True)
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=11, step=1)
        if st.button("Generate and score a synthetic student", type="primary"):
            st.session_state["demo"] = (prof, int(seed))
        if "demo" in st.session_state and up is None:
            p_, s_ = st.session_state["demo"]
            df, source_label, synthetic, complete = synthetic_student(p_, s_), f"synthetic · {SYNTHETIC_PROFILES[p_][0]} · seed {s_}", True, True
            st.download_button("Download this synthetic CSV", df.to_csv(index=False).encode("utf-8"), "synthetic_student.csv", "text/csv",
                               help="Try uploading it in the first tab, or edit it to see how predictions change.")

with right:
    if df is None:
        st.markdown("### Result")
        st.info("Upload a file, or generate a synthetic student, to see a prediction. Nothing is shown until real input is processed — "
                "there are no pre-filled example results.")
    else:
        try:
            prep = prepare(df, frozen, window_complete=complete)
        except Exception as e:                                   # malformed content that passed the format checks
            st.error(f"The file could not be processed: {type(e).__name__}: {e}")
            st.stop()
        st.markdown("### Result")
        if synthetic:
            theme.badges("synthetic")
        else:
            theme.badges("real", "frozen")
        st.caption(f"Input: **{source_label}**")
        ind = prep.indicators
        for w in prep.warnings:
            st.warning(w)
        if not prep.eligible:
            theme.callout("<b>No prediction: this student is outside the population the models were trained on.</b><ul>" +
                          "".join(f"<li>{theme.esc(r)}</li>" for r in prep.reasons) + "</ul>"
                          "The models learned from students with at least 5 events on at least 2 active days in their first 7 days, so a score here would be unreliable.", "bad", "⛔")
        else:
            try:
                res = predict_all(models, prep.features)
            except Exception as e:                               # never show a partial or invalid score
                st.error(f"No prediction could be made: {type(e).__name__}: {e}")
                st.stop()
            prim = res["hist_gb"]
            p = prim["p_inactive"]
            a, b = st.columns(2)
            with a:
                theme.kpi("Primary model · P(inactive for 30 days)", f"{100 * p:.0f}%", "payment-free HistGradientBoosting", accent=True)
            with b:
                verdict = "🔴 Flagged as at-risk" if prim["flag"] else "🟢 Not flagged"
                theme.kpi("Frozen-threshold decision", verdict, f"flag if probability ≥ {prim['threshold']:.3f}")
            agree = sum(r["flag"] for r in res.values())
            st.markdown(f"**Model agreement:** {agree} of {len(res)} models flag this student" + (" — the models agree." if agree in (0, len(res)) else " — the models disagree; treat the result as uncertain."))
            st.plotly_chart(charts.probability_bar(res, MODEL_LABEL), width="stretch", config={"displayModeBar": False})
            st.caption("Bars: predicted probability. Black ticks: each model's own frozen decision threshold (chosen on validation). A bar to the right of its tick means 'flagged'.")
            theme.callout(("<b>Synthetic example — illustration only.</b> " if synthetic else "") +
                          "The probability reflects how students with a similar first week behaved in the past. It is a statistical estimate, not a diagnosis, "
                          "and not a prediction of academic dropout. Do not use it to make decisions about an individual without human judgement.", "warn")

            st.markdown("#### Engagement indicators")
            r1 = st.columns(3)
            with r1[0]:
                theme.kpi("Learning events (week 1)", theme.fmt_int(ind["learning_events_in_window"]), f"{ind['payment_events_ignored']} payment event(s) ignored")
            with r1[1]:
                theme.kpi("Active days", str(ind["active_days"]), f"with activity in the first {K} days")
            with r1[2]:
                theme.kpi("Sessions", str(ind["sessions"]), "30-minute gap rule")
            r2 = st.columns(3)
            with r2[0]:
                theme.kpi("Since last event", f"{ind['recency_days']:.1f} d", f"at the end of day {K}")
            with r2[1]:
                theme.kpi("Active minutes", f"{ind['active_minutes']:.0f}", "time inside sessions")
            with r2[2]:
                theme.kpi("Events in last 24 h", str(ind["events_last_24h"]), "of the window")
            st.plotly_chart(charts.daily_activity(prep.daily_events, theme.ORANGE if synthetic else theme.BLUE), width="stretch", config={"displayModeBar": False})

            q = agg["primary_cohort_train"]["feature_quantiles_by_class"]
            f = prep.features.iloc[0]
            rows = []
            for key, lab in (("n_events", "Learning events"), ("n_active_days", "Active days"), ("n_sessions", "Sessions"), ("active_minutes", "Active minutes"),
                             ("recency_days", "Days since last event"), ("n_distinct_items", "Distinct items")):
                rows.append({"Indicator": lab, "This student": float(f[key]), "Median: stayed active": q[key]["still_active"]["0.5"],
                             "Median: went inactive": q[key]["future_inactive"]["0.5"]})
            st.markdown("#### Compared with the primary cohort")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.1f") for k in ("This student", "Median: stayed active", "Median: went inactive")})
            st.caption("Medians of students in the training split of the primary cohort (real data) who stayed active or went inactive. "
                       "A comparison, not an explanation of the prediction.")
            with st.expander(f"The {frozen['n_features']} features the model received"):
                st.dataframe(prep.features.T.rename(columns={0: "value"}), width="stretch")
            with st.expander("What was ignored or adjusted"):
                st.write({"first event (UTC)": ind["first_event_utc"], "prediction anchor (UTC)": ind["anchor_utc"],
                          "events after the anchor (ignored)": ind["events_after_anchor_ignored"], "payment events (ignored by design)": ind["payment_events_ignored"],
                          "exact duplicate rows dropped": ind["exact_duplicates_dropped"]})
