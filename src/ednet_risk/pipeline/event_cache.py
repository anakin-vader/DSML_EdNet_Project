"""One streamed pass over the zip -> compact Parquet event shards + per-user summary + verification counters.

Resumable (a finished chunk is skipped), deterministic (chunking depends only on the sorted entry list), and
memory-bounded (one chunk of users in memory per worker). Works unchanged for a 3k sample or all 297,915 users.
"""
from __future__ import annotations

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ..data.archive import read_user
from ..data.events import compact_events
from ..data.verify import Accumulator, build_report

DEFAULT_CHUNK = 5000


def _chunk_paths(out_dir: Path, i: int) -> tuple[Path, Path, Path]:
    stem = f"chunk_{i:04d}"
    return out_dir / f"{stem}.events.parquet", out_dir / f"{stem}.summary.parquet", out_dir / f"{stem}.acc.json"


def process_chunk(args: tuple) -> int:
    zip_path, entries, out_dir, i = args
    events_p, summary_p, acc_p = _chunk_paths(Path(out_dir), i)
    if acc_p.exists():  # written last => chunk complete
        return i
    acc, frames, rows = Accumulator(), [], []
    with zipfile.ZipFile(zip_path) as zf:
        for user_id, name in entries:
            df, issue = read_user(zf, name)
            compact = compact_events(user_id, df) if df is not None else None
            rows.append(acc.update(user_id, df, issue, compact))
            if compact is not None and len(compact):
                frames.append(compact)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(events_p, index=False)
    pd.DataFrame(rows).to_parquet(summary_p, index=False)
    acc_p.write_text(json.dumps(acc.to_json()), encoding="utf-8")
    return i


def build_cache(zip_path: str | Path, entries: list[tuple[int, str]], out_dir: str | Path,
                chunk_size: int = DEFAULT_CHUNK, workers: int = 1) -> dict:
    """Build the cache and return the aggregate verification report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [entries[i:i + chunk_size] for i in range(0, len(entries), chunk_size)]
    jobs = [(str(zip_path), c, str(out_dir), i) for i, c in enumerate(chunks)]
    if workers <= 1:
        for job in jobs:
            process_chunk(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(process_chunk, jobs))
    acc = Accumulator()
    summaries = []
    for i in range(len(chunks)):
        _, summary_p, acc_p = _chunk_paths(out_dir, i)
        acc.merge(Accumulator.from_json(json.loads(acc_p.read_text(encoding="utf-8"))))
        summaries.append(pd.read_parquet(summary_p))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_parquet(out_dir / "user_summary.parquet", index=False)
    return build_report(acc, summary)


def load_events(cache_dir: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Load all event shards (small samples only; full-scale code should iterate shards)."""
    files = sorted(Path(cache_dir).glob("chunk_*.events.parquet"))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
