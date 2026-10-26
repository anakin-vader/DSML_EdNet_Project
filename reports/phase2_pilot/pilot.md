# Phase 2 pilot (3,000-user sample; descriptive, no model selection)

Sample users: 3000; min events m=5; censoring guard: anchor+H <= sample max timestamp - 7 d (sample max = 2019-11-29 17:54:45.056000+00:00). Sufficient = >= 50 per class in sample (and >= 1000 per class projected to the full archive).

| K | H | cohort | eligible | excluded (n, %) | min-events | <2 days | no follow-up | % future-inactive | pos:neg | enough (sample / full) | recency ROC-AUC | recency PR-AUC (floor) | inactive users who later return |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 14 | all_eligible | 2757 | 243 (8.1%) | 102 | - | 141 | 85.1% | 2346:411 | yes / yes | 0.865 | 0.954 (0.85) | 6.0% |
| 3 | 14 | two_active_days | 352 | 2648 (88.3%) | 102 | 2535 | 11 | 32.4% | 114:238 | yes / yes | 0.692 | 0.500 (0.32) | 18.4% |
| 3 | 30 | all_eligible | 2686 | 314 (10.5%) | 102 | - | 212 | 83.7% | 2247:439 | yes / yes | 0.847 | 0.942 (0.84) | 4.4% |
| 3 | 30 | two_active_days | 342 | 2658 (88.6%) | 102 | 2535 | 21 | 30.7% | 105:237 | yes / yes | 0.701 | 0.489 (0.31) | 12.4% |
| 7 | 14 | all_eligible | 2747 | 253 (8.4%) | 90 | - | 163 | 88.6% | 2433:314 | yes / yes | 0.899 | 0.979 (0.89) | 6.6% |
| 7 | 14 | two_active_days | 468 | 2532 (84.4%) | 90 | 2425 | 17 | 49.4% | 231:237 | yes / yes | 0.762 | 0.722 (0.49) | 22.1% |
| 7 | 30 | all_eligible | 2688 | 312 (10.4%) | 90 | - | 222 | 87.1% | 2341:347 | yes / yes | 0.875 | 0.967 (0.87) | 4.8% |
| 7 | 30 | two_active_days | 455 | 2545 (84.8%) | 90 | 2425 | 30 | 45.9% | 209:246 | yes / yes | 0.750 | 0.687 (0.46) | 14.4% |
| 14 | 14 | all_eligible | 2727 | 273 (9.1%) | 82 | - | 191 | 91.8% | 2503:224 | yes / yes | 0.910 | 0.986 (0.92) | 6.9% |
| 14 | 14 | two_active_days | 525 | 2475 (82.5%) | 82 | 2368 | 25 | 64.2% | 337:188 | yes / yes | 0.823 | 0.878 (0.64) | 23.1% |
| 14 | 30 | all_eligible | 2682 | 318 (10.6%) | 82 | - | 236 | 89.7% | 2406:276 | yes / yes | 0.882 | 0.975 (0.90) | 4.6% |
| 14 | 30 | two_active_days | 512 | 2488 (82.9%) | 82 | 2368 | 38 | 58.6% | 300:212 | yes / yes | 0.802 | 0.832 (0.59) | 15.0% |
