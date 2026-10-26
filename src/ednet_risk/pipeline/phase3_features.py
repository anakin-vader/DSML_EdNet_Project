"""Phase 3: per-user feature table + cohort/label table + user-level splits, from the cached event shards.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase3_features --cache data/full --workers 8

Reads each cache shard once (no ZIP rescan), writes per-shard outputs (resumable: a shard with a .done marker is
skipped), then assembles `features.parquet` (user_id + features only), `cohort.parquet` (labels, flags, split) and
`reports/phase3_features/summary.json`. K, H, m, min_active_days and the split come from config/default.yaml.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, data_dir, load_config
from ..data.schema import ACTIONS, MS_PER_DAY
from ..features.behavior import PAYMENT_ACTIONS, feature_columns, window_table
from ..features.cohort import dedup_events
from ..features.splits import SPLITS, assign_splits


def _paths(out: Path, i: int) -> tuple[Path, Path, Path]:
    s = f"chunk_{i:04d}"
    return out / f"{s}.features.parquet", out / f"{s}.labels.parquet", out / f"{s}.done.json"


def process_shard(args: tuple) -> dict:
    shard, out_dir, i, K, H, m, gap, exclude = args
    f_p, l_p, d_p = _paths(Path(out_dir), i)
    if d_p.exists():                                  # written last => shard complete
        return json.loads(d_p.read_text(encoding="utf-8"))
    raw = pd.read_parquet(shard)
    ev, dropped = dedup_events(raw)
    feats, labels = window_table(ev, K, H, m, gap, exclude)
    feats.to_parquet(f_p, index=False)
    labels.to_parquet(l_p, index=False)
    info = {"shard": i, "users": int(ev["user_id"].nunique()), "events_raw": len(raw), "events_dedup": len(ev),
            "users_min_events": len(labels), "max_ts": int(ev["ts"].max())}
    d_p.write_text(json.dumps(info), encoding="utf-8")
    return info


def build_shards(cache: Path, out_dir: Path, cfg: dict, workers: int, exclude: tuple[int, ...] = ()) -> list[dict]:
    t = cfg["target"]
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(cache.glob("chunk_*.events.parquet"))
    jobs = [(str(s), str(out_dir), i, t["observation_days"], t["horizon_days"], t["min_events"], t["session_gap_minutes"], exclude)
            for i, s in enumerate(shards)]
    infos, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_shard, j) for j in jobs]
        for n, fu in enumerate(as_completed(futs), start=1):
            infos.append(fu.result())            # re-raises a failed shard instead of silently dropping it
            print(f"shard {n}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
    return sorted(infos, key=lambda d: d["shard"])


def assemble(out_dir: Path, infos: list[dict], cfg: dict) -> dict:
    t, sp = cfg["target"], cfg["split"]
    n = len(infos)
    feats = pd.concat([pd.read_parquet(_paths(out_dir, i)[0]) for i in range(n)], ignore_index=True)
    lab = pd.concat([pd.read_parquet(_paths(out_dir, i)[1]) for i in range(n)], ignore_index=True)
    assert (feats["user_id"].to_numpy() == lab["user_id"].to_numpy()).all(), "feature/label rows misaligned"
    g_max = max(d["max_ts"] for d in infos)           # censoring needs the global data end (working shared-clock assumption)
    h_ms = int(t["horizon_days"] * MS_PER_DAY)
    lab["censored"] = lab["anchor_ts"] + h_ms > g_max - t["censor_margin_days"] * MS_PER_DAY
    lab["in_secondary"] = ~lab["censored"]                                   # >= m events, followed up
    lab["in_primary"] = lab["in_secondary"] & (lab["active_days_window"] >= t["min_active_days"])
    lab["split"] = assign_splits(lab, sp, sp["seed"])
    keep = lab["in_secondary"].to_numpy()
    feats, lab = feats[keep].reset_index(drop=True), lab[keep].reset_index(drop=True)
    feats.to_parquet(out_dir / "features.parquet", index=False)
    lab.to_parquet(out_dir / "cohort.parquet", index=False)

    cols = feature_columns(feats)
    x = feats[cols].to_numpy(dtype=float)
    summary = {
        "config": {"K": t["observation_days"], "H": t["horizon_days"], "m": t["min_events"],
                   "min_active_days": t["min_active_days"], "censor_margin_days": t["censor_margin_days"],
                   "split": sp, "shared_clock": f"{t['shared_clock_status']} ({t['timestamps_shared_clock']})"},
        "users_total": sum(d["users"] for d in infos), "events_raw": sum(d["events_raw"] for d in infos),
        "events_dedup": sum(d["events_dedup"] for d in infos), "users_with_min_events": sum(d["users_min_events"] for d in infos),
        "data_max_ts_utc": str(pd.Timestamp(g_max, unit="ms", tz="UTC")),
        "n_features": len(cols), "features": cols,
        "numeric_validity": {"nan": int(np.isnan(x).sum()), "inf": int(np.isinf(x).sum()),
                             "constant_features": [c for c in cols if feats[c].nunique() <= 1],
                             "negative_in_nonnegative": [c for c in cols if (feats[c] < 0).any() and c != "trend_second_vs_first"]},
        "cohorts": {}, "user_id_unique": bool(feats["user_id"].is_unique),
        "features_content_hash": int(pd.util.hash_pandas_object(feats, index=False).sum() % (2**63)),
    }
    for name, flag in (("primary", "in_primary"), ("secondary_all_eligible", "in_secondary")):
        sub = lab[lab[flag]]
        summary["cohorts"][name] = {"eligible": len(sub), "pct_future_inactive": round(100 * float(sub["label"].mean()), 3),
                                    "splits": {s: {"users": int((sub["split"] == s).sum()),
                                                   "pct_future_inactive": round(100 * float(sub.loc[sub["split"] == s, "label"].mean()), 3)}
                                               for s in SPLITS}}
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=data_dir() / "full")
    ap.add_argument("--out", type=Path, default=None, help="default: <data_dir>/features")
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "phase3_features")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exclude-payment", action="store_true",
                    help="ablation: leave pay/refund/enroll_coupon events out of the FEATURES (cohort, labels, splits unchanged); "
                         "requires --out and --report so the verified tables are not overwritten")
    args = ap.parse_args(argv)
    cfg = load_config()
    exclude = tuple(ACTIONS.index(a) + 1 for a in PAYMENT_ACTIONS) if args.exclude_payment else ()
    if exclude and (args.out is None or args.report == PROJECT_ROOT / "reports" / "phase3_features"):
        ap.error("--exclude-payment needs explicit --out and --report (it must not overwrite the verified tables)")
    out = args.out or data_dir() / "features"
    infos = build_shards(args.cache, out, cfg, args.workers, exclude)
    summary = assemble(out, infos, cfg)
    summary["config"]["excluded_actions_from_features"] = list(PAYMENT_ACTIONS) if exclude else []
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
