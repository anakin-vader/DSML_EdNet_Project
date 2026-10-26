"""Anchor, cohort eligibility and future-inactivity label.

Leakage contract (tested): everything except `n_future`/`label` uses only events with `ts <= anchor`;
`n_future`/`label` use only events in `(anchor, anchor + H]`. Time is *relative to the user's first event*, so a constant
per-user timestamp shift cannot change any value. The only absolute-time quantity is the censoring guard, which is
meaningful only if timestamps share one calendar (see docs/methodology.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import MS_PER_DAY

COHORTS = ("all_eligible", "two_active_days")


def dedup_events(ev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows identical in every cached column (the cache keeps raw rows; features use this deduplicated view)."""
    out = ev.drop_duplicates(ignore_index=True)
    return out, len(ev) - len(out)


def user_windows(ev: pd.DataFrame, K: int, H: int, global_end_ms: int | None = None, margin_days: float = 7.0) -> pd.DataFrame:
    """One row per user with window aggregates, recency features, label and a censoring flag.

    `ev` needs columns user_id, ts. K/H in days. `censored` is True when anchor + H lies beyond
    `global_end_ms - margin_days` (always False if global_end_ms is None).
    """
    ev = ev[["user_id", "ts"]].sort_values(["user_id", "ts"], kind="stable")
    uid, ts = ev["user_id"].to_numpy(), ev["ts"].to_numpy()
    first = ev.groupby("user_id")["ts"].transform("min").to_numpy()
    rel = ts - first
    k_ms, h_ms = int(K * MS_PER_DAY), int(H * MS_PER_DAY)
    in_win = rel <= k_ms
    frame = pd.DataFrame({
        "user_id": uid, "in_win": in_win,
        "in_fut": (rel > k_ms) & (rel <= k_ms + h_ms),
        "after": rel > k_ms + h_ms,   # diagnostic only (label validity); never a feature
        "last24": in_win & (rel > k_ms - MS_PER_DAY),
        "last_win_rel": np.where(in_win, rel, -1),
        "day": np.where(in_win, rel // MS_PER_DAY, -1),
    })
    g = frame.groupby("user_id")
    out = pd.DataFrame({
        "n_window": g["in_win"].sum(), "n_future": g["in_fut"].sum(), "n_after": g["after"].sum(), "n_last24h": g["last24"].sum(),
        "last_win_rel": g["last_win_rel"].max(),
    })
    out["active_days_window"] = frame[frame["in_win"]].groupby("user_id")["day"].nunique().reindex(out.index).fillna(0).astype(int)
    out["first_ts"] = ev.groupby("user_id")["ts"].min()
    out["anchor_ts"] = out["first_ts"] + k_ms
    out["recency_days"] = (k_ms - out["last_win_rel"]) / MS_PER_DAY
    out["label"] = (out["n_future"] == 0).astype(int)  # 1 = future-inactive
    if global_end_ms is None:
        out["censored"] = False
    else:
        out["censored"] = out["anchor_ts"] + h_ms > global_end_ms - margin_days * MS_PER_DAY
    return out.reset_index()


def apply_cohort(table: pd.DataFrame, cohort: str, min_events: int) -> tuple[pd.DataFrame, dict]:
    """Sequential eligibility funnel. Criteria use only window (<= anchor) columns; censoring is applied last."""
    if cohort not in COHORTS:
        raise ValueError(cohort)
    funnel = {"users_with_events": len(table)}
    t = table[table["n_window"] >= min_events]
    funnel["excluded_min_events"] = len(table) - len(t)
    if cohort == "two_active_days":
        n0, t = len(t), t[t["active_days_window"] >= 2]
        funnel["excluded_single_active_day"] = n0 - len(t)
    n0, t = len(t), t[~t["censored"]]
    funnel["excluded_insufficient_followup"] = n0 - len(t)
    funnel["eligible"] = len(t)
    funnel["excluded_total"] = len(table) - len(t)
    funnel["excluded_pct"] = 100 * funnel["excluded_total"] / max(len(table), 1)
    funnel["censored_independent_of_cohort"] = int(table["censored"].sum())
    return t.reset_index(drop=True), funnel
