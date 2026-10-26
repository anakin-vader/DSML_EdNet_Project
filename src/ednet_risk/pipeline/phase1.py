"""Phase 1 CLI: verify the archive and build the event cache.

Laptop (sample):  .\\tasks.ps1 run -m ednet_risk.pipeline.phase1 --n 3000
Desktop (full):   .\\tasks.ps1 run -m ednet_risk.pipeline.phase1 --all --workers 10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..config import PROJECT_ROOT, data_dir, load_config, zip_path
from ..data.archive import list_user_entries, sample_entries
from .event_cache import DEFAULT_CHUNK, build_cache

LAPTOP_MAX_USERS = 10_000


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int, help="sample this many users (reproducible, seeded)")
    g.add_argument("--all", action="store_true", help="process every user (desktop only)")
    ap.add_argument("--seed", type=int, default=None, help="default: pilot.seed from config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--force-large", action="store_true", help=f"allow --n above {LAPTOP_MAX_USERS}")
    args = ap.parse_args(argv)

    if args.n and args.n > LAPTOP_MAX_USERS and not args.force_large:
        ap.error(f"--n {args.n} exceeds {LAPTOP_MAX_USERS}; use --all on the desktop or --force-large")
    cfg = load_config()
    seed = args.seed if args.seed is not None else cfg["pilot"]["seed"]

    t0 = time.time()
    entries = list_user_entries(zip_path())
    total = len(entries)
    if args.all:
        label, chosen = "full", entries
    else:
        label, chosen = f"sample_n{args.n}_seed{seed}", sample_entries(entries, args.n, seed)
    out_dir = data_dir() / label
    report = build_cache(zip_path(), chosen, out_dir, chunk_size=args.chunk_size, workers=args.workers)
    report["meta"] = {"mode": label, "users_in_archive": total, "users_processed": len(chosen), "seed": seed,
                      "chunk_size": args.chunk_size, "seconds": round(time.time() - t0, 1)}

    rep_dir = PROJECT_ROOT / "reports" / f"phase1_{label}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{label}: {len(chosen)}/{total} users in {report['meta']['seconds']}s -> {rep_dir / 'verification.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
