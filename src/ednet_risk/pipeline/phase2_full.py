"""Phase 2 on the FULL cache: the pilot's K/H/cohort grid, streamed shard by shard (never all events in RAM).

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase2_full --cache data/full

Users never span shards, so per-user windows are computed per shard on deduplicated events and only the small
per-user tables are kept. The censoring guard needs the global maximum timestamp, so it is applied after the pass
(same formula as `user_windows`). Descriptive only: no model is trained. Output: reports/phase2_full/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..data.schema import KT4_DOCUMENTED_START_MS, MS_PER_DAY
from ..features.cohort import COHORTS, apply_cohort, dedup_events, user_windows
from ..modeling.baselines import SCORES, evaluate_rule, recency_bucket_table

K_GRID, H_GRID = (3, 7, 14), (14, 30)
MIN_PER_CLASS = 1000
MARGINS = (("no_guard", None), ("margin_0d", 0.0), ("margin_7d", 7.0), ("margin_30d", 30.0))
N_BOOT = 100   # bootstrap resamples for the baseline CIs (cohorts here have 10^4-10^5 users)


def censor(table: pd.DataFrame, H: int, g_end: int, margin_days: float | None) -> pd.DataFrame:
    """Same rule as user_windows(global_end_ms=...): censored iff anchor + H > g_end - margin."""
    t = table.copy()
    t["censored"] = False if margin_days is None else t["anchor_ts"] + int(H * MS_PER_DAY) > g_end - margin_days * MS_PER_DAY
    return t


def scan_shards(cache: Path, m: int) -> dict:
    """One pass: per-user tables for every (K, H) plus clock/dedup accumulators."""
    files = sorted(cache.glob("chunk_*.events.parquet"))
    tables: dict[tuple[int, int], list[pd.DataFrame]] = {(K, H): [] for K in K_GRID for H in H_GRID}
    hours = np.zeros(24, dtype=np.int64)
    day_counts: dict[int, int] = {}
    first_day_counts: dict[int, int] = {}
    dd = dict(raw_events=0, deduplicated_events=0, users_with_duplicates_within_K_plus_H=0,
              users_changing_min_events_eligibility=0, users_changing_active_days=0, users_changing_label=0)
    g_max, first_before, first_on_start = 0, 0, 0
    users = 0
    for i, f in enumerate(files):
        raw = pd.read_parquet(f)
        ev, dropped = dedup_events(raw)
        # dedup effect at K=7, H=14 (illustrative, matches the pilot)
        a = user_windows(raw, 7, 14).set_index("user_id")
        b = user_windows(ev, 7, 14).set_index("user_id")
        dd["raw_events"] += len(raw)
        dd["deduplicated_events"] += len(ev)
        dd["users_with_duplicates_within_K_plus_H"] += int((a["n_window"].add(a["n_future"]) != b["n_window"].add(b["n_future"])).sum())
        dd["users_changing_min_events_eligibility"] += int(((a["n_window"] >= m) != (b["n_window"] >= m)).sum())
        dd["users_changing_active_days"] += int((a["active_days_window"] != b["active_days_window"]).sum())
        dd["users_changing_label"] += int((a["label"] != b["label"]).sum())
        ts = ev["ts"].to_numpy()
        hours += np.bincount((ts // 3_600_000) % 24, minlength=24)
        d, c = np.unique(ts // MS_PER_DAY, return_counts=True)
        for dk, cv in zip(d.tolist(), c.tolist()):
            day_counts[dk] = day_counts.get(dk, 0) + cv
        g_max = max(g_max, int(ts.max()))
        small = ev[["user_id", "ts"]]
        for (K, H), lst in tables.items():
            t = user_windows(small, K, H)
            lst.append(t)
            if (K, H) == (7, 14):
                first = t["first_ts"].to_numpy()
                first_before += int((first < KT4_DOCUMENTED_START_MS).sum())
                first_on_start += int(((first >= KT4_DOCUMENTED_START_MS) & (first < KT4_DOCUMENTED_START_MS + MS_PER_DAY)).sum())
                for dk, cv in zip(*[x.tolist() for x in np.unique(first // MS_PER_DAY, return_counts=True)]):
                    first_day_counts[dk] = first_day_counts.get(dk, 0) + cv
                users += len(t)
        print(f"shard {i + 1}/{len(files)} users so far {users}", flush=True)
    return {"tables": {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}, "hours": hours, "day_counts": day_counts,
            "first_day_counts": first_day_counts, "dedup": dd, "g_max": g_max, "users": users,
            "first_before": first_before, "first_on_start": first_on_start}


def clock_summary(s: dict) -> dict:
    days = np.array(sorted(s["day_counts"]))
    cnt = np.array([s["day_counts"][d] for d in days])
    wk = [cnt[days % 7 == k].mean() for k in range(7)]
    last = days.max()
    tail7 = cnt[days > last - 7].mean()
    prev30 = cnt[(days <= last - 7) & (days > last - 37)].mean()
    fd = np.array(sorted(s["first_day_counts"]))
    fc = np.array([s["first_day_counts"][d] for d in fd])
    h = s["hours"]
    to_date = lambda d: str(pd.Timestamp(int(d) * MS_PER_DAY, unit="ms").date())
    return {
        "global_max_ts_utc": str(pd.Timestamp(s["g_max"], unit="ms", tz="UTC")),
        "hour_of_day_utc_share": (h / h.sum()).round(4).tolist(),
        "hour_peak_to_trough": float(h.max() / max(h.min(), 1)),
        "weekday_cv": float(np.std(wk) / np.mean(wk)),
        "tail_final7d_vs_prev30d_daily_events": float(tail7 / prev30),
        "users_first_before_documented_start": s["first_before"],
        "first_event_on_documented_start_day": s["first_on_start"],
        "first_event_users_last_14_days_of_data": int(fc[fd > last - 14].sum()),
        "first_event_users_per_day_last_14": {to_date(d): int(c) for d, c in zip(fd[fd > last - 14], fc[fd > last - 14])},
        "daily_events_last_14": {to_date(d): int(c) for d, c in zip(days[-14:], cnt[-14:])},
        "daily_events_peak_day": {"date": to_date(days[cnt.argmax()]), "events": int(cnt.max())},
        "first_event_date_range": [to_date(fd.min()), to_date(fd.max())],
        "interpretation": "descriptive; see HANDOFF.md / docs for the reasoning and limits",
    }


def run_config(tables: dict, K: int, H: int, cohort: str, m: int, g_end: int, seed: int) -> dict:
    base = tables[(K, H)]
    elig, funnel = apply_cohort(censor(base, H, g_end, 7.0), cohort, m)
    y = elig["label"].to_numpy()
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    res = {"K": K, "H": H, "cohort": cohort, "funnel": funnel, "positives": n_pos, "negatives": n_neg,
           "pct_future_inactive": 100 * n_pos / max(len(y), 1), "class_balance": f"{n_neg}:{n_pos} (neg:pos)",
           "sufficient": bool(min(n_pos, n_neg) >= MIN_PER_CLASS),
           "reactivation_after_horizon_pct": float(100 * (elig.loc[elig["label"] == 1, "n_after"] > 0).mean()) if n_pos else None,
           "recency_buckets": recency_bucket_table(elig) if len(elig) else [],
           "baselines": {name: evaluate_rule(y, fn(elig), seed, N_BOOT) for name, fn in SCORES.items()} if len(elig) else {}}
    sens = {}
    for label, margin in MARGINS:
        e, f = apply_cohort(censor(base, H, g_end, margin), cohort, m)
        sens[label] = {"eligible": f["eligible"], "pct_future_inactive": float(100 * e["label"].mean()) if len(e) else None}
    res["censoring_sensitivity"] = sens
    return res


def to_markdown(r: dict) -> str:
    L = ["# Phase 2 on the full cache (descriptive, no model selection)", "",
         f"Users: {r['users']}; min events m={r['min_events']}; censoring guard: anchor+H <= max timestamp - 7 d "
         f"(max = {r['clock']['global_max_ts_utc']}). Sufficient = >= {MIN_PER_CLASS} per class.", "",
         "| K | H | cohort | eligible | excluded (n, %) | min-events | <2 days | no follow-up | % future-inactive | pos:neg | enough | recency ROC-AUC [95% CI] | recency PR-AUC (floor) | inactive users who later return |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["configs"]:
        f, b = c["funnel"], c["baselines"].get("recency_days", {})
        auc = f"{b['roc_auc']:.3f} [{b['roc_auc_ci95'][0]:.3f}-{b['roc_auc_ci95'][1]:.3f}]" if b.get("status") == "ok" else "n/a"
        pr = f"{b['pr_auc']:.3f} ({b['prevalence_pr_auc_floor']:.2f})" if b.get("status") == "ok" else "n/a"
        L.append(f"| {c['K']} | {c['H']} | {c['cohort']} | {f['eligible']} | {f['excluded_total']} ({f['excluded_pct']:.1f}%) | "
                 f"{f['excluded_min_events']} | {f.get('excluded_single_active_day', '-')} | {f['excluded_insufficient_followup']} | "
                 f"{c['pct_future_inactive']:.1f}% | {c['positives']}:{c['negatives']} | {'yes' if c['sufficient'] else 'NO'} | {auc} | {pr} | "
                 f"{c['reactivation_after_horizon_pct']:.1f}% |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "phase2_full")
    args = ap.parse_args(argv)
    cfg = load_config()
    m, seed = cfg["target"]["min_events"], cfg["pilot"]["seed"]

    s = scan_shards(args.cache, m)
    g_end = s["g_max"]
    result = {"users": s["users"], "min_events": m, "global_end_ms": g_end, "clock": clock_summary(s), "dedup": s["dedup"] | {
                  "dropped": s["dedup"]["raw_events"] - s["dedup"]["deduplicated_events"]},
              "configs": [run_config(s["tables"], K, H, c, m, g_end, seed) for K in K_GRID for H in H_GRID for c in COHORTS]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "pilot.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
