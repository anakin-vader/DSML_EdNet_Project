import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ednet_risk.app_support import charts, theme  # noqa: E402
from ednet_risk.app_support.loaders import need, overview, report  # noqa: E402
from ednet_risk.app_support.reports import MODELS  # noqa: E402
from ednet_risk.app_support.theme import MODEL_LABEL  # noqa: E402

theme.setup("Fairness & Limitations", "⚖️")
abl, test, o = need(report, "ablation"), need(report, "test"), need(overview)

theme.hero("Fairness & Model Limitations", "What happens when payment status is allowed — or not allowed — to influence the predictions, who is flagged, "
           "and what these results can and cannot tell us.", "RESPONSIBLE USE")
theme.callout("<b>Predictions identify possible future inactivity, not confirmed academic dropout.</b> A flag means \"this student's first week looks like "
              "that of students who later went quiet for 30 days\". It is not a judgement about the student and not evidence they will fail.", "warn", "⚠️")

# ------------------------------------------------------------------------------------------------ ablation
theme.section("1 · The payment-feature ablation",
              "Payment events (<code>pay</code>, <code>refund</code>, <code>enroll_coupon</code>) record commercial status, not learning behaviour. We tested how much the models lean on them.")
tim = abl["payment_timing_train_val"]
g = abl["payer_groups_validation"]
a, b, c = st.columns(3)
with a:
    theme.kpi("Students who pay in week 1", theme.pct(g["share_payers"]), "primary cohort, validation split")
with b:
    theme.kpi("Inactive: payers vs non-payers", f"{100 * g['inactive_rate_payers']:.0f}% vs {100 * g['inactive_rate_non_payers']:.0f}%", "a very large raw gap")
with c:
    theme.kpi("Payers who pay on day 0", theme.pct(tim["share_first_pay_on_day0"], 0), "payment is mostly an onboarding status")
st.markdown(
    "Four features count payment events directly, and payment events also feed other features (event counts, shares, recency, sessions). "
    "So the ablation has two versions: **A** drops the four payment columns; **B** (the approach we adopted) removes payment events from *every* feature. "
    "Cohort, labels and splits are identical in all versions, and the models keep their originally selected hyperparameters (no re-tuning).")
theme.badges("val")
r, bo = abl["results_validation"], abl["paired_bootstrap_variant_vs_original"]
variants = {"Original (72 features, with payment)": "{m}", "A · 4 payment columns dropped (68)": "{m}__A_drop_4_columns", "B · payment events removed (68) — adopted": "{m}__B_payment_events_removed"}
series = {name: [r[key.format(m=m)]["pr_auc"] for m in MODELS] for name, key in variants.items()}
cols = dict(zip(variants, [theme.GRAY, "#6da7ec", theme.BLUE]))
st.plotly_chart(charts.grouped([MODEL_LABEL[m] for m in MODELS], series, cols, "Validation PR-AUC", fmt=".3f", yrange=(0.5, 0.85)), width="stretch", config={"displayModeBar": False})
rows = []
for m in MODELS:
    for name, key in list(variants.items())[1:]:
        d = bo[m][key.format(m=m)]["pr_auc"]
        rows.append({"Model": MODEL_LABEL[m], "Variant": name, "Δ PR-AUC vs original": d["mean_delta"], "95% interval": f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Δ PR-AUC vs original": st.column_config.NumberColumn(format="%+.3f")})
vr = abl["paired_bootstrap_vs_recency"]["recency_B"]["hist_gb__B_payment_events_removed"]["pr_auc"]
drops = [-bo[m][f"{m}__B_payment_events_removed"]["pr_auc"]["mean_delta"] for m in MODELS]
theme.callout(f"Removing payment information from every feature costs {min(drops):.3f}–{max(drops):.3f} PR-AUC on validation; every drop is statistically clear but small. Without payment, HistGradientBoosting "
              f"still beats a recency baseline built from learning events only: Δ PR-AUC {vr['mean_delta']:+.3f} [{vr['ci95'][0]:+.3f}, {vr['ci95'][1]:+.3f}]. "
              "Without payment, the top drivers are all learning behaviours (recency, active minutes, distinct items, gaps between sessions).", "info")

theme.section("2 · Original versus payment-free model on the held-out test set")
theme.badges("test")
t = test["results"]
ref, prim = t["hist_gb__REFERENCE_72_features"], t["hist_gb"]
d = test["paired_bootstrap"]["primary_vs_its_72_feature_reference"]["vs_reference"]["hist_gb"]["pr_auc"]
rows = [{"Model": "Primary · payment-free HistGradientBoosting", **{k: prim[k] for k in ("pr_auc", "roc_auc", "precision", "recall", "f1")}},
        {"Model": "Reference · 72-feature HistGradientBoosting (with payment)", **{k: ref[k] for k in ("pr_auc", "roc_auc", "precision", "recall", "f1")}}]
st.dataframe(pd.DataFrame(rows).rename(columns={"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1"}),
             hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("PR-AUC", "ROC-AUC", "Precision", "Recall", "F1")})
st.caption(f"The payment-free model gives up {-d['mean_delta']:.3f} PR-AUC [{-d['ci95'][1]:.3f}, {-d['ci95'][0]:.3f}] on the test set. "
           "The 72-feature models were pre-specified references only; their test scores played no part in choosing the primary model.")

# ------------------------------------------------------------------------------------------------ who is flagged
theme.section("3 · Who gets flagged? Payers versus non-payers (held-out test)", "Payers are "
              f"{theme.pct(test['payer_groups']['share_payers'], 0)} of the test students. Both groups are scored by the same model with the same frozen threshold.")
theme.badges("test")
pg = test["payer_groups"]
colors = {"Payers": theme.BLUE, "Non-payers": theme.ORANGE}
a, b = st.columns(2)
for col, key, title in ((a, "primary_hist_gb", "Primary · payment-free HistGradientBoosting"), (b, "reference_72_hist_gb", "Reference · 72-feature (with payment)")):
    x = pg[key]
    series = {"Payers": [x["payers"]["flagged_rate"], x["payers"]["recall"], x["payers"]["precision"]],
              "Non-payers": [x["non_payers"]["flagged_rate"], x["non_payers"]["recall"], x["non_payers"]["precision"]]}
    with col:
        st.markdown(f"**{title}**")
        st.plotly_chart(charts.grouped(["Share flagged", "Recall", "Precision"], series, colors, "", fmt=".2f", height=320), width="stretch", config={"displayModeBar": False})
rows = []
for key, name in (("primary_hist_gb", "Primary (payment-free)"), ("reference_72_hist_gb", "Reference (72 features)")):
    for grp in ("payers", "non_payers"):
        x = pg[key][grp]
        rows.append({"Model": name, "Group": "Payers" if grp == "payers" else "Non-payers", "Students": x["n"], "Truly inactive": x["inactive_rate"],
                     "Flagged": x["flagged_rate"], "Recall": x["recall"], "Precision": x["precision"], "Predicted inactive (mean)": x["mean_predicted"],
                     "AUC within group": x["roc_auc_within_group"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    "Students": st.column_config.NumberColumn(format="%d"), **{k: st.column_config.NumberColumn(format="%.3f") for k in
                                                                ("Truly inactive", "Flagged", "Recall", "Precision", "Predicted inactive (mean)", "AUC within group")}})
pp, pn, rp, rn = pg["primary_hist_gb"]["payers"], pg["primary_hist_gb"]["non_payers"], pg["reference_72_hist_gb"]["payers"], pg["reference_72_hist_gb"]["non_payers"]
st.markdown(
    f"- **With payment (reference):** only **{theme.pct(rp['recall'], 0)}** of payers who really go inactive are caught, against {theme.pct(rn['recall'], 0)} of non-payers.\n"
    f"- **Payment-free (primary):** payer recall rises to **{theme.pct(pp['recall'], 0)}** (non-payers {theme.pct(pn['recall'], 0)}), but the model now flags "
    f"**{theme.pct(pp['flagged_rate'], 0)}** of payers with precision only **{theme.pct(pp['precision'], 0)}** — more false alarms for payers than for non-payers "
    f"(precision {theme.pct(pn['precision'], 0)}).\n"
    f"- **Calibration by group:** the payment-free model predicts {pp['mean_predicted']:.2f} on average for payers who are actually inactive {pp['inactive_rate']:.2f} of the time — "
    "it over-predicts inactivity for them because it cannot see their status.\n"
    f"- Ranking quality inside each group is similar (AUC {pp['roc_auc_within_group']:.2f} vs {pn['roc_auc_within_group']:.2f}); the differences come from different base rates and a single "
    "global threshold.")

# ------------------------------------------------------------------------------------------------ false alarms
theme.section("4 · False alarms and missed students")
c = prim["confusion"]
flagged = c["tp"] + c["fp"]
a, b, c2 = st.columns(3)
with a:
    theme.kpi("False alarms", theme.pct(c["fp"] / flagged, 0), f"of {theme.fmt_int(flagged)} flagged students stayed active")
with b:
    theme.kpi("Missed", theme.pct(c["fn"] / (c["fn"] + c["tp"]), 0), f"of {theme.fmt_int(c['fn'] + c['tp'])} future-inactive students were not flagged")
with c2:
    theme.kpi("Flagged overall", theme.pct(prim["predicted_positive_rate"], 0), "at the F1-optimal frozen threshold")
st.markdown("The threshold maximises F1, which favours catching inactive students over avoiding false alarms. A deployment that contacts every flagged student "
            "would contact many who did not need it; a stricter threshold trades recall for precision (see *Model Comparison*).")

# ------------------------------------------------------------------------------------------------ limitations
tb = test["paired_bootstrap"]["payment_free_models_vs_recency"]["vs_reference"]["hist_gb"]
theme.section("5 · What these results do not show")
theme.callout("<b>Removing payment information does not prove the model is fair.</b> It reduces one known dependence on a commercial, plausibly "
              "socioeconomic variable and narrows — but does not close — the payer/non-payer gaps above. Other attributes (age, country, device, "
              "disability, prior knowledge) are not available in EdNet-KT4 and could not be audited, and engagement itself can reflect unequal circumstances.", "bad")
st.markdown(f"""
- **Target is a proxy.** It is *no learning event in the 30 days after day 7*; {o['reactivation']:.1f}% of students labelled future-inactive come back later (a lower bound).
- **Cohort restriction.** Only students with ≥ 5 events on ≥ 2 active days in week 1 are modelled ({theme.fmt_int(o['primary'])} of {theme.fmt_int(o['students'])}); the results say nothing about one-session visitors.
- **Modest gain.** On the test set the primary model beats the recency rule by {tb['pr_auc']['mean_delta']:.3f} PR-AUC and {tb['f1']['mean_delta']:.3f} F1; most of the signal is "how recently and how often the student was active".
- **Shifted timestamps.** The dataset authors shifted timestamps; a shared calendar is a documented working assumption used only for the right-censoring guard.
- **Engagement-only features.** Answer correctness is not available; no causal claims — an intervention may not change a flagged student's outcome.
- **One platform, one period.** Performance may not transfer to other courses or populations; the models should be re-validated before any real use.
- **Not done (time):** secondary-cohort models and sensitivity to other observation windows/horizons.
""")
