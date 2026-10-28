# Likely viva questions and concise answers

Numbers are from `reports/phase5_test/metrics.json` (held-out test) unless marked validation.

## Problem and data
**Q1. What exactly do you predict? Is it dropout?**
No. EdNet has no dropout labels. The target is *future inactivity*: no event in the 30 days after day 7 (`anchor = first event + 7 d`).
It is a behavioural proxy; 13.3% of "inactive" students return later, and some may have finished learning elsewhere.

**Q2. Why 7 days and 30 days?**
Chosen on descriptive evidence from the full archive, not model scores: K=7 keeps the task "early"; H=30 gives a balanced label (45.5%
positive), few late returners (13% vs 21% at H=14) and little censoring loss. Locked before any model was trained.

**Q3. Why only 47,139 of 297,915 students?**
Requiring ≥5 events and ≥2 active days in week 1 plus enough follow-up. Most students are one-session users, so without the
second-day rule 86% are "inactive" and always predicting inactive scores F1 0.93 — a meaningless benchmark. Cost: results describe
engaged-but-fragile learners only.

**Q4. What is in the dataset?**
297,915 students, 131.4 M events (enter, respond, submit, audio/video, pay, quit …), with source and platform. No correctness (the
contents file is not part of KT4), so features are engagement-only.

**Q5. How did you handle the shifted timestamps?**
Features use only time relative to each student's first event. A shared calendar is a documented *working assumption* used solely
for the right-censoring guard (users without 30 days of observable follow-up are excluded); the guard's effect on the positive rate is
≤0.3 pt across margins. No calendar features, no temporal holdout.

## Method and leakage
**Q6. How do you prevent leakage?**
One row per user and user-level splits; features use `ts <= anchor` only; label inputs sit in a separate table; scaling/imputation fit on
train; thresholds chosen on validation; test touched once. Tests perturb the future, shift users in time, shuffle and re-shard.
A double label-permutation check gives AUC ≈ 0.50.

**Q7. How was the test set protected?**
Configuration (features, models, thresholds, SHA-256 of model files) was frozen and committed (82f4686) before the test run. The script
verifies the commit and hashes, runs once and writes a lock file; there is no `--force`.

**Q8. Why PR-AUC as the main metric?**
Class prevalence is 45.5%, and the decision is about identifying the at-risk class; PR-AUC is judged against the 0.455 prevalence floor.
We also report ROC-AUC, precision, recall, F1, accuracy, Brier and ECE. Accuracy alone is misleading in the degenerate secondary cohort.

**Q9. How were hyperparameters and thresholds chosen?**
Small fixed grids on the validation split (PR-AUC); the decision threshold maximises F1 on validation. Grids were flat (spread ≤0.005),
so tuning barely mattered.

**Q10. Why compare with a recency baseline?**
Days since last activity is a strong one-feature rule (ROC-AUC 0.767). A model is only useful if it beats it; we test with a paired
bootstrap (2,000 resamples, same students for all models).

## Models and results
**Q11. Why these three models?**
Logistic Regression: interpretable linear baseline (needs log-transform and scaling). Random Forest: bagged trees, handles non-linearity
and interactions, robust. Gradient boosting (HistGradientBoosting): sequential trees, usually the strongest on tabular data, native
early stopping. Trees need no scaling.

**Q12. What are the results?**
HGB (primary): PR-AUC 0.750, ROC-AUC 0.808, F1 0.736, precision 0.629, recall 0.888, accuracy 0.710. RF 0.747/0.806/0.734; LR
0.728/0.801/0.733; recency 0.681/0.767/0.713.

**Q13. Does ML really beat the baseline?**
Yes, modestly and significantly: ΔPR-AUC +0.068 [0.053, 0.083], ΔROC-AUC +0.041, ΔF1 +0.023 [0.016, 0.029]; all CIs exclude 0. The
F1 gain is small; the value is in ranking.

**Q14. Which model is best, and are they different?**
HGB is nominally best. RF vs HGB: ΔPR-AUC −0.003 [−0.008, +0.002], indistinguishable. LR is lower (−0.022 [−0.032, −0.012]) but the most
explainable. HGB was designated primary before the test.

**Q15. Is there overfitting?**
Validation vs test PR-AUC is 0.748 vs 0.750, and ECE is 0.011, so no optimism gap and good calibration.

**Q16. Why is recall 0.89 but precision only 0.63?**
The max-F1 threshold favours catching inactive students, so 64% of students are flagged. Raising the threshold trades recall for
precision (e.g. validation: top 30% flagged → precision 0.78, recall 0.51). The right point depends on intervention cost — a policy choice.

**Q17. What drives predictions?**
Recency, active minutes, number of distinct items, gaps between sessions and number of active days (permutation importance on
validation). All actionable learning behaviours.

**Q18. Why not deep learning / SHAP / XGBoost?**
Tabular features, ~33k training rows and the need for transparency favour classical models; the gain from deeper models is unlikely
to justify the cost. Listed as future work, not claimed.

**Q18a. Why is accuracy only 71%? Did you try to improve it?**
The frozen threshold maximises F1, so the model flags 64% of students to reach recall 0.89; the false alarms lower accuracy. I checked
this without touching the test set. On validation, moving the threshold to about 0.5 gives about 0.735 accuracy but recall falls to
about 0.74; that is a validation figure, chosen on the same split, not a test result. I then tested 18 extra features describing each
student's own rhythm (last-session size, recency relative to their usual gaps, daily activity over the last week) with 5-fold
cross-validation on the training data only: accuracy changed by +0.0005 and ROC-AUC by +0.002, below the minimum I had fixed in
advance (+0.005), so I kept the original model. This does not prove 80% is impossible; it shows that, with these engagement features
and this target, accuracy stays at about 71-73%, and the model's value is ranking (ROC-AUC 0.81 vs 0.77 for recency).

**Q18b. Why not pick the best threshold and report 73%?**
Because the threshold was selected on validation data, and the test split was already used once for the frozen configuration. Reporting
a new test number for a changed threshold would be a second look at the test set. The frozen operating point is a documented,
recall-oriented policy choice; the threshold is adjustable in practice according to intervention capacity.

## Payment and fairness
**Q19. What is the payment ablation and why did you do it?**
Payment (pay/refund/coupon) is commercial status; payers go inactive 23% vs 54%. Dropping those features costs 0.008–0.018 PR-AUC, removing
payment events everywhere costs 0.023–0.033, yet payment-free models still beat payment-free recency. We chose payment-free as primary:
not actionable and plausibly a socioeconomic proxy.

**Q20. Is the model fair?**
We do not claim that. Payment-free primary on test: flags 46% of payers vs 71% of non-payers; recall 81% vs 90%; precision 0.41 vs 0.69;
over-predicts payers' inactivity (0.33 vs 0.23). The gap narrowed (72-feature model detects only 49% of inactive payers) but remains,
and no other group attributes are available to audit.

## Limitations and extensions
**Q21. Biggest limitations?**
Proxy target; cohort conditioned on a second active day; engagement-only features; one platform/period; calendar assumption;
no secondary-cohort models or K/H sensitivity runs; no causal claims; test curves not stored.

**Q22. How would the system be used?**
As a ranking tool for instructors after week 1 to prioritise outreach, with the threshold set by capacity, and with monitoring for
group disparities. It should not trigger automatic penalties.

**Q23. What would you do next?**
Run the secondary cohort and K/H sensitivity with a full train/val/test protocol; add correctness features if the contents file is
available; audit more subgroups; evaluate a real intervention.

## Dashboard / engineering
**Q24. How do you know the dashboard shows real numbers?**
Every number is read from `reports/**/*.json` written by real runs; a test checks overview figures equal the verified ones; the Predict
page uses hash-checked frozen models and the identical feature path (a parity test reproduces stored features to 1e-9 on real students).

**Q25. What happens if models are missing?**
The Predict page says so and shows no prediction; the other pages still work. This is covered by a test.

**Q26. How is the data protected?**
EdNet is CC BY-NC 4.0; data, parquet shards and model binaries are git-ignored; only small aggregate reports are tracked. Uploads are
processed in memory and never stored.
