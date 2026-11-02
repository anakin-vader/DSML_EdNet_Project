import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ednet_risk.app_support import charts, theme  # noqa: E402
from ednet_risk.app_support.loaders import need, report, validation  # noqa: E402
from ednet_risk.app_support.reports import MODELS, VARIANT_B  # noqa: E402
from ednet_risk.app_support.theme import MODEL_LABEL  # noqa: E402

theme.setup("Model Comparison", "🧪")
test, val, agg = need(report, "test"), need(validation), need(report, "aggregates")
abl, val72, frozen = need(report, "ablation"), need(report, "validation"), need(report, "frozen_final")

theme.hero("Model Comparison", "Logistic Regression, Random Forest and HistGradientBoosting, each trained without any payment information, "
           "against simple rules. The primary model is the payment-free HistGradientBoosting.", "PRIMARY COHORT · PAYMENT-FREE MODELS")

EVAL_TEST, EVAL_VAL = "Held-out test (final)", "Validation (used to pick settings)"


def _keep_one_selected() -> None:
    """Clicking the active segment clears a segmented control; one evaluation set must always stay selected."""
    if st.session_state.eval_set is None:
        st.session_state.eval_set = st.session_state.eval_set_last


st.session_state.setdefault("eval_set", EVAL_TEST)
st.session_state.setdefault("eval_set_last", EVAL_TEST)
choice = st.segmented_control("Evaluation set", [EVAL_TEST, EVAL_VAL], key="eval_set", on_change=_keep_one_selected,
                              help="Test was evaluated exactly once after everything was frozen. Validation was used to choose hyperparameters and decision thresholds, so its numbers are slightly optimistic.")
st.session_state.eval_set_last = choice or EVAL_TEST
is_test = choice != EVAL_VAL
if is_test:
    theme.badges("test", "frozen")
    results, n, prev = test["results"], test["n"], test["prevalence"]
    theme.callout(f"<b>Held-out test, n = {theme.fmt_int(n)} students ({theme.pct(prev)} future-inactive).</b> Evaluated once with the thresholds frozen on validation. "
                  "Nothing was tuned after seeing these numbers.", "info")
else:
    theme.badges("val", "frozen")
    results, n, prev = {**val}, val72["split_sizes"]["val"], val72["prevalence"]["val"]
    theme.callout(f"<b>Validation, n = {theme.fmt_int(n)} students.</b> The same split was used to select hyperparameters and thresholds, so these numbers are "
                  "<b>optimistic</b>. Use the held-out test view for the final claims.", "warn")

prim = results["hist_gb"]
cols = st.columns(5)
for col, (lab, key, sub) in zip(cols, [("PR-AUC", "pr_auc", "primary metric"), ("ROC-AUC", "roc_auc", ""), ("F1", "f1", "frozen threshold"),
                                       ("Precision", "precision", "of flagged students"), ("Recall", "recall", "of future-inactive")]):
    with col:
        theme.kpi(f"Primary · {lab}", f"{prim[key]:.3f}", sub, accent=(key == "pr_auc"))

# ---------------------------------------------------------------- metric table
theme.section("Metrics", "Positive class = future inactivity. Thresholds were frozen on the validation split (maximum F1).")
order = ["hist_gb", "random_forest", "logreg", "recency"] + (["low_recent_activity", "always_predict_inactive", "majority_class_predict_active"] if is_test else [])
show_ref = False
if is_test:
    show_ref = st.toggle("Also show the 72-feature reference models (include payment information; not eligible to replace the primary model)", value=False)
    if show_ref:
        order += ["hist_gb__REFERENCE_72_features", "random_forest__REFERENCE_72_features", "logreg__REFERENCE_72_features"]
rows = []
for k in order:
    r = results[k]
    name = MODEL_LABEL.get(k, k.replace("__REFERENCE_72_features", "").replace("hist_gb", "HistGradientBoosting").replace("random_forest", "Random Forest")
                           .replace("logreg", "Logistic Regression") + " · 72-feature REFERENCE")
    rows.append({"Model": ("★ " if k == "hist_gb" else "") + name, "PR-AUC": r["pr_auc"], "ROC-AUC": r["roc_auc"], "Precision": r["precision"], "Recall": r["recall"],
                 "F1": r["f1"], "Accuracy": r["accuracy"], "Balanced acc.": r["balanced_accuracy"], "Brier": r.get("brier"), "ECE": r.get("ece")})
metric_cols = ("PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "Balanced acc.", "Brier", "ECE")
table = pd.DataFrame(rows)
for c_ in metric_cols:                                    # text; pandas turns a missing Brier/ECE into NaN, which must not print as "nan"
    table[c_] = table[c_].map(theme.fmt_metric)
st.dataframe(table, hide_index=True, width="stretch")
st.caption("★ primary model. Brier and ECE (expected calibration error) apply to probability models only (N/A for the rule-based baselines); lower is better. "
           "'Always predict inactive' has recall 1 and precision equal to the prevalence — a trivial strategy that F1 alone would flatter.")

a, b = st.columns(2)
with a:
    theme.section("PR-AUC", "Higher is better; dotted line = a model with no skill")
    st.plotly_chart(charts.metric_bars(results, "pr_auc", [k for k in order if "REFERENCE" not in k and k not in ("always_predict_inactive", "majority_class_predict_active")],
                                       "PR-AUC", floor=prev), width="stretch", config={"displayModeBar": False})
with b:
    theme.section("F1 at the frozen threshold")
    st.plotly_chart(charts.metric_bars(results, "f1", [k for k in order if "REFERENCE" not in k and k not in ("majority_class_predict_active",)], "F1"),
                    width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------- bootstrap
theme.section("Do the models really beat the recency baseline?",
              "Paired bootstrap (the same resampled students for every model). If the interval excludes zero, the difference is not just sampling noise.")
if is_test:
    boot = test["paired_bootstrap"]["payment_free_models_vs_recency"]
    bd = boot["vs_reference"]
else:
    bd = {m: abl["paired_bootstrap_vs_recency"]["recency_B"][f"{m}__{VARIANT_B}"] for m in MODELS}
ref_name = "recency baseline"
a, b = st.columns(2)
with a:
    st.markdown("**Δ PR-AUC**")
    st.plotly_chart(charts.delta_forest(bd, "pr_auc", ref_name, list(MODELS)), width="stretch", config={"displayModeBar": False})
with b:
    st.markdown("**Δ F1**")
    st.plotly_chart(charts.delta_forest(bd, "f1", ref_name, list(MODELS)), width="stretch", config={"displayModeBar": False})
if is_test:
    amongst = test["paired_bootstrap"]["among_payment_free_models_ref_hist_gb"]["vs_reference"]
    rf, lr = amongst["random_forest"]["pr_auc"], amongst["logreg"]["pr_auc"]
    theme.callout(f"All three models beat recency (intervals above zero). The gain in F1 is small (about {bd['hist_gb']['f1']['mean_delta']:+.2f} for the primary model), so the "
                  f"practical benefit is a better <i>ranking</i> of students. Among the models: Random Forest vs HistGradientBoosting Δ PR-AUC {rf['mean_delta']:+.3f} "
                  f"[{rf['ci95'][0]:+.3f}, {rf['ci95'][1]:+.3f}] — {'indistinguishable' if not rf['ci_excludes_zero'] else 'different'}; Logistic Regression "
                  f"{lr['mean_delta']:+.3f} [{lr['ci95'][0]:+.3f}, {lr['ci95'][1]:+.3f}] — {'indistinguishable' if not lr['ci_excludes_zero'] else 'lower'}.", "info")

# ---------------------------------------------------------------- confusion matrices
theme.section("Confusion matrices", "Rows: what really happened. Each cell shows the count and its share of the row.")
cols = st.columns(3)
for col, m in zip(cols, MODELS):
    with col:
        st.plotly_chart(charts.confusion(results[m]["confusion"], MODEL_LABEL[m] + (" ★" if m == "hist_gb" else ""), theme.MODEL_COLOR[m]),
                        width="stretch", config={"displayModeBar": False})
c = prim["confusion"]
flagged = c["tp"] + c["fp"]
st.caption(f"Primary model: of {theme.fmt_int(flagged)} students flagged as at-risk, {theme.fmt_int(c['fp'])} ({theme.pct(c['fp'] / flagged, 0)}) are false alarms; "
           f"it misses {theme.fmt_int(c['fn'])} of {theme.fmt_int(c['tp'] + c['fn'])} truly future-inactive students ({theme.pct(c['fn'] / (c['tp'] + c['fn']), 0)}).")

# ---------------------------------------------------------------- calibration + trade-off
theme.section("Calibration", "When a model says 0.7, do about 70% of such students go inactive?")
if is_test:
    st.plotly_chart(charts.reliability({m: test["results"][m]["reliability"] for m in MODELS}), width="stretch", config={"displayModeBar": False})
    st.caption("Ten equal-sized bins of predicted probability on the held-out test set. Points on the dotted diagonal are perfectly calibrated.")
else:
    theme.callout("Reliability bins were stored for the held-out test only. On validation the summary scores are shown in the table above (Brier, ECE).", "info")

theme.section("Decision threshold and the precision–recall trade-off",
              "Flagging more students catches more future-inactive students (recall) but raises false alarms (lower precision). Which point is right is a policy choice.")
theme.badges("test")
rows = test["primary_tradeoff"]
st.plotly_chart(charts.tradeoff(rows, test["results"]["hist_gb"]["predicted_positive_rate"]), width="stretch", config={"displayModeBar": False})
st.caption("Primary model on the held-out test split, computed from the saved evaluation. The dashed line marks the frozen threshold "
           f"({frozen['models']['hist_gb']['threshold']:.3f}), chosen to maximise F1 on validation; it flags {theme.pct(test['results']['hist_gb']['predicted_positive_rate'], 0)} of students.")
with st.expander("Operating points as a table"):
    st.dataframe(pd.DataFrame([{"Students flagged": r["predicted_positive_rate"], "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"]} for r in rows]),
                 hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Students flagged", "Precision", "Recall", "F1")})

# ---------------------------------------------------------------- curves (validation)
theme.section("Precision–recall and ROC curves")
theme.badges("val")
cur = agg["validation_curves"]
a, b = st.columns(2)
with a:
    st.plotly_chart(charts.curves(cur, "pr", [*MODELS, "recency"]), width="stretch", config={"displayModeBar": False})
with b:
    st.plotly_chart(charts.curves(cur, "roc", [*MODELS, "recency"]), width="stretch", config={"displayModeBar": False})
st.caption(f"Curves are drawn from the frozen models' scores on the validation split (n = {theme.fmt_int(cur['n'])}). The one-time test evaluation stored its "
           "metrics, confusion matrices and reliability bins but not per-student scores, and the test set is not re-scored, so test curves are not available.")

theme.section("How to read this page")
st.markdown("- **PR-AUC** summarises precision across all recall levels; the 'no-skill' value equals the share of future-inactive students.\n"
            "- **ROC-AUC** is the chance that a random future-inactive student is scored above a random active one (0.5 = chance).\n"
            "- **Thresholded metrics** (precision, recall, F1, accuracy, confusion matrices) depend on the frozen decision threshold.\n"
            "- The recency baseline flags students whose last event was long ago; beating it is the real test of whether the extra features add value.")
