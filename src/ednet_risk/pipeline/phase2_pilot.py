"""Phase 2 pilot: compare observation windows (K), horizons (H) and cohorts on the cached sample.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase2_pilot --cache data/sample_n3000_seed42

Descriptive only: no model is trained and no configuration is selected by a score. Output: reports/phase2_pilot/.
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
from .event_cache import load_events

K_GRID, H_GRID = (3, 7, 14), (14, 30)
MIN_PER_CLASS_SAMPLE = 50       # per class, in the 3k-user pilot
MIN_PER_CLASS_FULL = 1000       # per class, projected to the full archive
FULL_USERS = 297_915


def clock_reassessment(ev: pd.DataFrame) -> dict:
    ts = ev["ts"].to_numpy()
    hours = (ts // 3_600_000) % 24
    by_hour = np.bincount(hours, minlength=24)
    days = ts // MS_PER_DAY
    d, c = np.unique(days, return_counts=True)
    wk = [c[d % 7 == k].mean() for k in range(7)]
    last = d.max()
    tail7 = c[d > last - 7].mean()
    prev30 = c[(d <= last - 7) & (d > last - 37)].mean()
    first = ev.groupby("user_id")["ts"].min()
    return {
        "global_max_ts_utc": str(pd.Timestamp(ts.max(), unit="ms", tz="UTC")),
        "hour_of_day_utc_share": (by_hour / by_hour.sum()).round(4).tolist(),
        "hour_peak_to_trough": float(by_hour.max() / max(by_hour.min(), 1)),
        "weekday_cv": float(np.std(wk) / np.mean(wk)),
        "tail_final7d_vs_prev30d_daily_events": float(tail7 / prev30),
        "users_first_before_documented_start": int((first < KT4_DOCUMENTED_START_MS).sum()),
        "first_event_on_documented_start_day": int(((first >= KT4_DOCUMENTED_START_MS) & (first < KT4_DOCUMENTED_START_MS + MS_PER_DAY)).sum()),
        "interpretation": "descriptive; see HANDOFF.md / docs for the reasoning and limits",
    }


def run_config(ev: pd.DataFrame, K: int, H: int, cohort: str, m: int, g_end: int, seed: int) -> dict:
    table = user_windows(ev, K, H, g_end, margin_days=7)
    elig, funnel = apply_cohort(table, cohort, m)
    y = elig["label"].to_numpy()
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    scale = FULL_USERS / len(table)  # sample -> full-archive extrapolation (assumes the sample is representative)
    res = {"K": K, "H": H, "cohort": cohort, "funnel": funnel,
           "positives": n_pos, "negatives": n_neg,
           "pct_future_inactive": 100 * n_pos / max(len(y), 1),
           "class_balance": f"{n_neg}:{n_pos} (neg:pos)",
           "sufficient_in_sample": bool(min(n_pos, n_neg) >= MIN_PER_CLASS_SAMPLE),
           "projected_full_positives": round(n_pos * scale), "projected_full_negatives": round(n_neg * scale),
           "sufficient_projected_full": bool(min(n_pos, n_neg) * scale >= MIN_PER_CLASS_FULL),
           # label validity: share of future-inactive users with activity after the horizon (a lower bound: later
           # activity can be censored by the end of the data)
           "reactivation_after_horizon_pct": float(100 * (elig.loc[elig["label"] == 1, "n_after"] > 0).mean()) if n_pos else None,
           "recency_buckets": recency_bucket_table(elig) if len(elig) else [],
           "baselines": {name: evaluate_rule(y, fn(elig), seed) for name, fn in SCORES.items()} if len(elig) else {}}
    # sensitivity of the positive rate to the censoring rule (same cohort criteria, different guard)
    sens = {}
    for label, margin in (("no_guard", None), ("margin_0d", 0.0), ("margin_7d", 7.0), ("margin_30d", 30.0)):
        t = user_windows(ev, K, H, None if margin is None else g_end, margin or 0.0)
        e, f = apply_cohort(t, cohort, m)
        sens[label] = {"eligible": f["eligible"], "pct_future_inactive": float(100 * e["label"].mean()) if len(e) else None}
    res["censoring_sensitivity"] = sens
    return res


def dedup_effect(ev_raw: pd.DataFrame, ev: pd.DataFrame, m: int) -> dict:
    """How deduplication changes counts, eligibility and labels (K=7, H=14 as an illustration)."""
    a = user_windows(ev_raw, 7, 14).set_index("user_id")
    b = user_windows(ev, 7, 14).set_index("user_id")
    return {
        "raw_events": len(ev_raw), "deduplicated_events": len(ev), "dropped": len(ev_raw) - len(ev),
        "users_with_duplicates_within_K_plus_H": int((a["n_window"].add(a["n_future"]) != b["n_window"].add(b["n_future"])).sum()),
        "users_changing_min_events_eligibility": int(((a["n_window"] >= m) != (b["n_window"] >= m)).sum()),
        "users_changing_active_days": int((a["active_days_window"] != b["active_days_window"]).sum()),
        "users_changing_label": int((a["label"] != b["label"]).sum()),
    }


def to_markdown(r: dict) -> str:
    L = ["# Phase 2 pilot (3,000-user sample; descriptive, no model selection)", "",
         f"Sample users: {r['sample_users']}; min events m={r['min_events']}; censoring guard: anchor+H <= sample max timestamp - 7 d "
         f"(sample max = {r['clock']['global_max_ts_utc']}). Sufficient = >= {MIN_PER_CLASS_SAMPLE} per class in sample "
         f"(and >= {MIN_PER_CLASS_FULL} per class projected to the full archive).", "",
         "| K | H | cohort | eligible | excluded (n, %) | min-events | <2 days | no follow-up | % future-inactive | pos:neg | enough (sample / full) | recency ROC-AUC | recency PR-AUC (floor) | inactive users who later return |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["configs"]:
        f, b = c["funnel"], c["baselines"].get("recency_days", {})
        auc = f"{b['roc_auc']:.3f}" if b.get("status") == "ok" else "n/a"
        pr = f"{b['pr_auc']:.3f} ({b['prevalence_pr_auc_floor']:.2f})" if b.get("status") == "ok" else "n/a"
        L.append(f"| {c['K']} | {c['H']} | {c['cohort']} | {f['eligible']} | {f['excluded_total']} ({f['excluded_pct']:.1f}%) | "
                 f"{f['excluded_min_events']} | {f.get('excluded_single_active_day', '-')} | {f['excluded_insufficient_followup']} | "
                 f"{c['pct_future_inactive']:.1f}% | {c['positives']}:{c['negatives']} | "
                 f"{'yes' if c['sufficient_in_sample'] else 'NO'} / {'yes' if c['sufficient_projected_full'] else 'NO'} | {auc} | {pr} | {c['reactivation_after_horizon_pct']:.1f}% |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "phase2_pilot")
    args = ap.parse_args(argv)
    cfg = load_config()
    m, seed = cfg["target"]["min_events"], cfg["pilot"]["seed"]

    ev_raw = load_events(args.cache, ["user_id", "ts", "action", "source", "platform", "item_prefix", "item_num"])
    ev, dropped = dedup_events(ev_raw)
    g_end = int(ev["ts"].max())
    result = {
        "sample_users": int(ev["user_id"].nunique()), "min_events": m, "global_end_ms_sample": g_end,
        "clock": clock_reassessment(ev), "dedup": dedup_effect(ev_raw, ev, m),
        "configs": [run_config(ev[["user_id", "ts"]], K, H, c, m, g_end, seed) for K in K_GRID for H in H_GRID for c in COHORTS],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "pilot.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
