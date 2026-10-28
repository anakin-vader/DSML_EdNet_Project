"""Build the pace features for the primary-cohort TRAIN users only (32,997). Test and validation users' events are never
materialised: shards are read with a user_id filter. Output: pace_train.parquet in this folder (git-untracked data).
Run: .venv\\Scripts\\python.exe experiments\\phase8b_pace_cv\\build_features.py [--workers 4]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from ednet_risk.features.cohort import dedup_events   # noqa: E402
from pace_features import NEW_FEATURES, pace_table    # noqa: E402


def one(args):
    shard, ids = args
    ev = pd.read_parquet(shard, filters=[("user_id", "in", ids.tolist())])      # other users are never decoded into memory
    if ev.empty:
        return None
    ev, _ = dedup_events(ev)
    return pace_table(ev, np.unique(ev["user_id"].to_numpy()))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    coh = pd.read_parquet(ROOT / "data/features_nopay/cohort.parquet", columns=["user_id", "in_primary", "split"])
    ids = np.sort(coh.loc[coh["in_primary"] & (coh["split"] == "train"), "user_id"].to_numpy())
    print(f"train primary users: {len(ids)}", flush=True)
    shards = sorted((ROOT / "data/full").glob("chunk_*.events.parquet"))
    t0, parts = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(one, [(str(s), ids) for s in shards]), 1):
            if r is not None:
                parts.append(r)
            print(f"shard {i}/{len(shards)} ({time.time() - t0:.0f}s)", flush=True)
    pace = pd.concat(parts, ignore_index=True).sort_values("user_id", ignore_index=True)
    assert len(pace) == len(ids) and (pace["user_id"].to_numpy() == ids).all(), "user set differs from the train cohort"

    # agreement with the stored payment-free 68-feature table (same users, same definitions)
    stored = pd.read_parquet(ROOT / "data/features_nopay/features.parquet").set_index("user_id").loc[ids]
    chk = {"recency_days": "_recency_days", "n_sessions": "_n_sessions", "n_last24h": "_n_last24h",
           "mean_intersession_gap_hours": "_mean_isg_h", "max_intersession_gap_hours": "_max_isg_h"}
    for s, p in chk.items():
        d = np.abs(stored[s].to_numpy(dtype=float) - pace[p].to_numpy(dtype=float)).max()
        print(f"parity {s}: max|diff| = {d:.3e}")
        assert d < 1e-6, f"{s} disagrees with the stored table"
    out = pace[["user_id", *NEW_FEATURES]]
    assert np.isfinite(out[NEW_FEATURES].to_numpy()).all()
    out.to_parquet(HERE / "pace_train.parquet", index=False)
    print(out[NEW_FEATURES].describe().T[["mean", "min", "max"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
