# Phase 8A: validation-only accuracy audit (EXPERIMENT, not a release artifact)

Scope: frozen payment-free (68-feature) LR / RF / HGB bundles, scored on the **validation** split only (n = 7,071, 45.52% future-inactive).
Test split never loaded; nothing fitted; the 34 files under `reports/`, `models/`, `config/` hashed before and after: 0 changed.
All numbers below are VALIDATION numbers (thresholds were also chosen on this split, so they are optimistic). Reproduce: `audit.py`.

| Validation | Frozen thr | Acc @ frozen | Max acc (thr) | Bal. acc @ max | Best acc with recall >= 0.80 (thr) | P / R at that point | Split-half honest max-acc |
|---|---|---|---|---|---|---|---|
| Majority class (predict active) | - | 0.5448 | - | 0.5 | - | 0 / 0 | - |
| Logistic Regression | 0.3575 | 0.7109 | 0.7330 (0.480) | 0.7352 | 0.7261 (0.425) | 0.665 / 0.804 | 0.731 +/- 0.005 |
| Random Forest | 0.3885 | 0.7213 | 0.7344 (0.500) | 0.7340 | 0.7286 (0.430) | 0.668 / 0.804 | 0.732 +/- 0.006 |
| **HistGB (primary)** | **0.3512** | **0.7108** | **0.7351 (0.505)** | 0.7353 | **0.7259 (0.435)** | 0.665 / 0.801 | 0.733 +/- 0.005 |
| (ref) 72-feature HGB | 0.3948 | 0.7435 | 0.7565 (0.490) | - | 0.7478 | - | - |

HGB confusion matrices (tn/fp/fn/tp): frozen thr 2234/1618/427/2792 (FPR 0.420, FNR 0.133, flags 62%); max-accuracy thr 2823/1029/844/2375 (FPR 0.267, FNR 0.262, flags 48%);
recall>=0.80 thr 2556/1296/642/2577 (FPR 0.336, FNR 0.199). Full sweeps (thr 0.05-0.95, step 0.005, all metrics) are written to `sweep_val_*.csv` by `audit.py` (local, untracked; the repo ignores `*.csv`).

Reading: 71% is the cost of the max-F1 / high-recall operating point. Threshold moves buy about +2.4 points (to ~73.5%) and plateau there (flat from 0.485 to 0.515).
80% is NOT reachable by thresholds. A binormal yardstick says 80% accuracy at this prevalence needs AUC ~0.88; the models have 0.80.
Even the payment-inclusive reference tops out at 75.6%. Accuracy reaches 80% only when the model may abstain on ~30% of students (selective accuracy at 70% coverage ~0.80).
Accuracy by recency band (HGB, p>=0.5): <1d 0.857, 1-2d 0.738, 2-3d 0.637, 3-5d 0.652, 5-7d 0.739. The middle bands are close to coin flips: that is where the errors are.
