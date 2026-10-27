# Demonstration guide (for the professor-facing session)

Suggested length: 10–12 minutes + questions. Everything shown is real: reports are saved pipeline outputs, and predictions
come from the frozen models. The only synthetic content is the Predict page's demo student, which is badged
"SYNTHETIC DEMO — NOT A REAL STUDENT".

## 0. Before you walk in (5 minutes)
1. Machine with the **model files**: `models/final/` (`manifest.json` + 3 `.joblib`) must exist. They are git-ignored, so copy
   them from the desktop (USB / cloud drive) into the repo's `models/final/`. Without them four pages work and the Predict
   page says "model files are not available" — it never fakes a prediction.
2. On a machine with the models, `.\tasks.ps1 verify` should say PASS (it checks hashes, thresholds and real inference).
   Then `.\tasks.ps1 setup` (once), `.\tasks.ps1 test` (expect all pass; a few skip without models/ZIP), then `.\tasks.ps1 app`.
3. Open http://localhost:8501, click through all five pages once, and have a copy of `reports/phase5_test/comparison.md` ready as
   a fallback. The ZIP and the feature tables are **not** needed for the demo.
4. If the dashboard cannot run at all, present `docs/results.md` and `docs/project_report.md` (screenshots are not stored in git, so
   capture any you want while the app runs); say clearly that the live app was unavailable.

## 1. The story in one minute (say this first)
"EdNet has 298 thousand students and 131 million click events but no dropout labels. So we predict **future inactivity**: after a
student's first 7 days, will they stay silent for the next 30? We focus on students who were active on at least two days, build
68 first-week behaviour features, train three models, and compare them with a simple recency rule on a test set touched exactly
once. The models beat the rule modestly; we also show where they are weaker and what payment data does to fairness."

## 2. Page by page
| Page | What to show | Key message |
|---|---|---|
| **Overview** | Funnel 297,915 → 47,139; class balance 45.5% inactive; "future inactivity ≠ dropout"; headline test result | Scope and honesty: proxy target, engaged-but-fragile cohort |
| **Student Engagement Analytics** | Tabs: population histograms (heavy tail, most students one session); eligibility & K/H grid; inactivity by active days / recency | Early behaviour is informative: more active days and fresher activity → lower risk. Recency alone has AUC 0.77, so it is a strong baseline |
| **Model Comparison** | Test table with the ★ primary model; bootstrap forest (all intervals above 0); confusion matrix; calibration; threshold trade-off; flip to *Validation* and show the badge change | ML beats recency (PR-AUC 0.750 vs 0.681) but F1 gain is only +0.02; RF ≈ HGB, LR slightly lower; no optimism gap (val 0.748 vs test 0.750) |
| **Fairness & Limitations** | Payment ablation table; payer vs non-payer flagged rates; "what these results do not show" | Payment status acts as a socioeconomic proxy; removing it narrows the gap (recall for payers 49% → 81%) but does **not** prove fairness |
| **Student Risk Prediction** | Click the synthetic "steady" and "fading" demo students; read the primary probability, flag, three-model comparison, indicators vs cohort medians. Optionally upload a real KT4 CSV | Same feature code as training; the flag uses the threshold frozen on validation; a student with <5 events or <2 active days is refused with a reason |

## 3. The ML workflow (end to end — one slide's worth)
Raw KT4 zip (streamed, never extracted) → verification (CRC, schema, duplicates) → event cache → cohort & label (K=7, H=30, ≥5
events, ≥2 active days, censoring guard) → 72 first-week features (no future, relative time only) → user-level 70/15/15 split →
fit on train, tune and pick threshold on validation → payment ablation → **freeze and commit** → single test run → paired
bootstrap vs recency → dashboard from saved reports + frozen models.

## 4. Things to say proactively (it builds credibility)
- "Target is a proxy; 13% of 'inactive' students come back later."
- "The headline gain over the baseline is modest; we report it as it is."
- "We chose the payment-free model even though it is 0.02 PR-AUC lower, because payment is not actionable and proxies SES."
- "The test set was evaluated once; thresholds and models were frozen and committed first (commit 82f4686)."
- "Not done: secondary-cohort models and K/H sensitivity experiments; these are future work."

## 5. Things not to say
- Do not call the target "dropout" or the model "accurate" without saying 71% accuracy / PR-AUC 0.75.
- Do not say the model is "fair" or "unbiased".
- Do not present the synthetic demo student as a real prediction.
- Do not claim temporal generalisation: there is no temporal holdout (timestamps are shifted).

## 6. If something goes wrong
| Symptom | Fix |
|---|---|
| Predict page: "model files are not available" | Copy `models/final/` from the desktop; the manifest hash-check refuses tampered or mismatched files by design |
| `streamlit` not found | Use `.\tasks.ps1 app` (uses `.venv`), not a global `streamlit` |
| Port in use | `.\tasks.ps1 app --server.port 8502` |
| Some tests skip | Normal without models/ZIP/features |
| Questions about a number | Every dashboard number is in `reports/**/*.json`; `reports/phase5_test/metrics.json` is the test source |
