# CLAUDE.md — project conventions

**Project:** Early Student Disengagement and Dropout Risk Prediction (EdNet-KT4), DSML academic project.
Project state lives in `HANDOFF.md` — read it first, update it at the end of every session.

## Non-negotiables
- EdNet has **no dropout labels**. The target is *future inactivity* (no events in `(anchor, anchor+H]`, `anchor = first_event + K`). Never call it "confirmed dropout".
- **K=14, H=30, m=5 are hypotheses** until the pilot locks them using *descriptive* criteria only — never model test performance.
- **Timestamps are shifted** by the dataset authors ("shifted by fixed values"; scope unspecified). Use only within-user relative time. No calendar features, global end-date censoring, or temporal holdout until the clock test supplies evidence (`timestamps_shared_clock` in `config/default.yaml`).
- **No leakage:** user-level splits (one row per user); features use `ts <= anchor` only; preprocessing fit on train only; thresholds chosen on validation; test touched once.
- Always compare ML models against the recency baseline (paired bootstrap).
- **Never commit** datasets, parquet shards, model binaries, venvs, `.env`, credentials. EdNet is CC BY-NC 4.0 — do not redistribute data.
- **Never invent results.** Dashboard numbers come only from `reports/<run>/metrics.json` written by real runs; synthetic data must be badged as synthetic and never shown with accuracy.
- Do not extract the full archive; stream from the zip (`zipfile`) one user at a time.

## Machines
- **Demo environment:** scaffolding, synthetic tests, ≤~3k-user samples, docs, dashboard skeleton. No full extraction, no heavy training.
- **Full-pipeline environment:** full verification, feature build, tuning, final training. GPU not required for the sklearn models.

## Conventions
- Python ≥3.11, `src/ednet_risk/` package, `tests/` with pytest, config in `config/default.yaml`.
- Machine paths via env vars: `EDNET_ZIP`, `EDNET_DATA_DIR`. No hard-coded absolute paths.
- Pure, testable functions in `features/`; pipelines in `pipeline/` are thin and resumable; seeds from config.
- Windows/PowerShell: `.\tasks.ps1 setup|test|git-path|app`. Git comes from GitHub Desktop (`tasks.ps1 git-path` adds it to the session PATH; folder name `app-X.Y.Z` changes on update).
- Commit small, one phase per commit; confirm before `git push`.
- Match surrounding style; docstrings short; comments explain *why*.
