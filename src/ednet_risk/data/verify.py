"""Streaming data verification. Accumulators are mergeable so chunks can be processed in parallel and resumed."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .schema import COLUMNS, KT4_DOCUMENTED_START_MS, MS_PER_DAY, VOCABS

_VOCAB_COLS = {"action_type": "action", "source": "source", "platform": "platform"}
_NULL_COLS = ["item_id", "cursor_time", "source", "user_answer", "platform"]
_DEDUP_KEY = ["timestamp", "action_type", "item_id", "source", "platform"]


class Accumulator:
    """Counters over users/events. Per-user rows are returned by `update`, not stored here."""

    def __init__(self) -> None:
        self.c: Counter = Counter()          # scalar counts
        self.nulls: Counter = Counter()      # column -> null cells
        self.vocab: dict[str, Counter] = {k: Counter() for k in _VOCAB_COLS}
        self.daily: Counter = Counter()      # day index (ts // 1 day) -> events
        self.rows_by_action: Counter = Counter()
        self.nulls_by_action: dict[str, Counter] = {c: Counter() for c in _NULL_COLS}
        self.dup_by_action: Counter = Counter()

    def update(self, user_id: int, df: pd.DataFrame | None, issue: str | None, compact: pd.DataFrame | None) -> dict:
        self.c["users"] += 1
        row = {"user_id": user_id, "n_events": 0, "first_ts": np.nan, "last_ts": np.nan,
               "active_days": 0, "n_respond": 0, "issue": issue or ""}
        if issue:
            self.c[f"users_{issue}"] += 1
            return row
        n = len(df)
        self.c["events_raw"] += n
        for col in COLUMNS:
            self.nulls[col] += int(df[col].isna().sum())
        for col in _VOCAB_COLS:
            self.vocab[col].update(df[col].dropna().value_counts().to_dict())
        self.c["respond_missing_answer"] += int(((df["action_type"] == "respond") & df["user_answer"].isna()).sum())
        dup = df.duplicated()
        self.c["duplicate_rows"] += int(dup.sum())  # identical in all 7 columns
        if dup.any():
            self.dup_by_action.update(df.loc[dup, "action_type"].fillna("<missing>").value_counts().to_dict())
        # rows the compact cache treats as duplicates (cursor_time/user_answer are not kept in the cache)
        self.c["key_duplicate_rows"] += int(df.duplicated(subset=_DEDUP_KEY).sum())
        act = df["action_type"].fillna("<missing>")
        self.rows_by_action.update(act.value_counts().to_dict())
        isna = df[_NULL_COLS].isna()
        for col in _NULL_COLS:
            counts = isna[col].groupby(act).sum()
            self.nulls_by_action[col].update(counts[counts > 0].astype(int).to_dict())
        raw_ts = pd.to_numeric(df["timestamp"], errors="coerce")
        bad = int(raw_ts.isna().sum())
        self.c["bad_timestamps"] += bad
        if bad:
            self.c["users_bad_timestamp"] += 1
        valid = raw_ts.dropna().to_numpy()
        if len(valid) > 1 and (np.diff(valid) < 0).any():
            self.c["users_unsorted"] += 1
        for col, vocab_key in _VOCAB_COLS.items():
            unseen = df[col].dropna()[~df[col].dropna().isin(VOCABS[vocab_key])]
            self.c[f"unseen_{col}"] += len(unseen)
        if len(compact):
            days, counts = np.unique(compact["ts"].to_numpy() // MS_PER_DAY, return_counts=True)
            self.daily.update(dict(zip(days.tolist(), counts.tolist())))
            self.c["events_valid"] += len(compact)
            row.update(n_events=len(compact), first_ts=int(compact["ts"].iloc[0]), last_ts=int(compact["ts"].iloc[-1]),
                       active_days=len(days), n_respond=int((compact["action"] == VOCABS["action"].index("respond") + 1).sum()))
        return row

    def merge(self, other: "Accumulator") -> "Accumulator":
        self.c.update(other.c)
        self.nulls.update(other.nulls)
        for k in self.vocab:
            self.vocab[k].update(other.vocab[k])
        self.daily.update(other.daily)
        self.rows_by_action.update(other.rows_by_action)
        self.dup_by_action.update(other.dup_by_action)
        for col in _NULL_COLS:
            self.nulls_by_action[col].update(other.nulls_by_action[col])
        return self

    def to_json(self) -> dict:
        return {"c": dict(self.c), "nulls": dict(self.nulls), "vocab": {k: dict(v) for k, v in self.vocab.items()},
                "daily": {str(k): v for k, v in self.daily.items()},
                "rows_by_action": dict(self.rows_by_action), "dup_by_action": dict(self.dup_by_action),
                "nulls_by_action": {k: dict(v) for k, v in self.nulls_by_action.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "Accumulator":
        acc = cls()
        acc.c.update(d["c"])
        acc.nulls.update(d["nulls"])
        for k, v in d["vocab"].items():
            acc.vocab[k].update(v)
        acc.daily.update({int(k): v for k, v in d["daily"].items()})
        acc.rows_by_action.update(d.get("rows_by_action", {}))
        acc.dup_by_action.update(d.get("dup_by_action", {}))
        for col, v in d.get("nulls_by_action", {}).items():
            acc.nulls_by_action[col].update(v)
        return acc


def _iso(ms: float) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").strftime("%Y-%m-%d")


def clock_evidence(summary: pd.DataFrame, daily: Counter) -> dict:
    """Descriptive evidence on whether timestamps share one calendar (inputs to the shared-clock decision).

    Not a verdict: a human reads these against the rules in docs/methodology.md.
    """
    s = summary[summary["n_events"] > 0]
    if s.empty:
        return {}
    gmax = s["last_ts"].max()
    out = {
        "first_ts_min": _iso(s["first_ts"].min()), "first_ts_max": _iso(s["first_ts"].max()),
        "last_ts_min": _iso(s["last_ts"].min()), "last_ts_max": _iso(gmax),
        "share_first_before_documented_start": float((s["first_ts"] < KT4_DOCUMENTED_START_MS).mean()),
        "share_last_within_7d_of_max": float((s["last_ts"] >= gmax - 7 * MS_PER_DAY).mean()),
        "share_last_within_30d_of_max": float((s["last_ts"] >= gmax - 30 * MS_PER_DAY).mean()),
        "first_ts_by_month": pd.to_datetime(s["first_ts"], unit="ms").dt.strftime("%Y-%m").value_counts().sort_index().to_dict(),
        "last_ts_by_month": pd.to_datetime(s["last_ts"], unit="ms").dt.strftime("%Y-%m").value_counts().sort_index().to_dict(),
    }
    if daily:
        days = np.array(sorted(daily))
        vals = np.array([daily[d] for d in days], dtype=float)
        # day-of-week effect: coefficient of variation of mean daily events per (day_index % 7); ~0 => no shared weekly cycle
        means = [vals[days % 7 == k].mean() for k in range(7) if (days % 7 == k).any()]
        out["weekday_cycle_cv"] = float(np.std(means) / np.mean(means)) if len(means) == 7 else None
        out["active_calendar_days"] = int(len(days))
    return out


def missing_by_action(acc: Accumulator) -> dict:
    """Null share per (column, action_type), classified so structural missingness is not mistaken for corruption.

    structural = always null for that action; never_null = fully populated; partial = mixed (investigate).
    """
    out: dict = {}
    for col in _NULL_COLS:
        table = {}
        for action, rows in sorted(acc.rows_by_action.items()):
            n_null = acc.nulls_by_action[col].get(action, 0)
            share = n_null / rows
            kind = "structural" if share == 1 else "never_null" if share == 0 else "partial"
            table[action] = {"rows": rows, "null": n_null, "share": share, "kind": kind}
        out[col] = table
    return out


def build_report(acc: Accumulator, summary: pd.DataFrame) -> dict:
    """Aggregate verification report (no per-user rows) suitable for committing."""
    ok = summary[summary["n_events"] > 0]
    q = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    span = (ok["last_ts"] - ok["first_ts"]) / MS_PER_DAY

    def quant(x: pd.Series) -> dict:
        return {f"p{int(p * 100)}": float(x.quantile(p)) for p in q} | {"max": float(x.max()), "mean": float(x.mean())}

    n_events = max(acc.c["events_raw"], 1)
    return {
        "counts": dict(acc.c),
        "null_share_by_column": {k: acc.nulls[k] / n_events for k in COLUMNS},
        "vocab": {k: dict(v.most_common()) for k, v in acc.vocab.items()},
        "missing_by_action": missing_by_action(acc),
        "duplicates_by_action": dict(acc.dup_by_action.most_common()),
        "events_per_user": quant(ok["n_events"]) if len(ok) else {},
        "span_days_per_user": quant(span) if len(ok) else {},
        "active_days_per_user": quant(ok["active_days"]) if len(ok) else {},
        "share_users_single_event": float((ok["n_events"] == 1).mean()) if len(ok) else None,
        "clock_evidence": clock_evidence(summary, acc.daily),
    }
