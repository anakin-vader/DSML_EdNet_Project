"""Phase 8B EXPERIMENT (not a release artifact): pace-relative features for the primary payment-free table.

Leakage contract (see test_pace_features.py): same window as `window_table` (events with rel <= K days of the user's first
event, rel measured from the first event of ALL actions), same payment-free view (pay/refund/enroll_coupon rows left out of the
features), same session rule (gap > 30 min). Every value uses events with ts <= anchor only; time is relative to the user's own
first event / the anchor, so a per-user constant shift changes nothing. No calendar feature. Label inputs never enter.
Denominators that can be 0 are floored (1 h for gaps, 1 day for active-day gaps) so a student with no gap history is read as
"never paused" rather than dividing by zero; `n_sessions` / `n_active_days` already tell the model when history is absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ednet_risk.data.schema import ACTIONS, MS_PER_DAY
from ednet_risk.features.behavior import PAYMENT_ACTIONS

PAYMENT_CODES = tuple(ACTIONS.index(a) + 1 for a in PAYMENT_ACTIONS)
H_MS = 3_600_000
NEW_FEATURES = [
    "last_session_events", "last_session_minutes", "last_session_share_of_events", "last_session_start_hours_before_anchor",
    "gap_before_last_session_hours", "last_vs_prev_session_events_delta", "last_vs_prev_session_minutes_delta",
    "recency_over_mean_session_gap", "recency_over_max_session_gap", "recency_exceeds_max_gap",
    "recency_over_mean_active_day_gap", "recent_vs_earlier_rate",
    *[f"events_ago_{j}_{j + 1}d" for j in range(1, 7)],
]


def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)


def pace_table(ev: pd.DataFrame, user_ids: np.ndarray, K: int = 7, min_events: int = 5, session_gap_min: float = 30.0,
               exclude_actions: tuple[int, ...] = PAYMENT_CODES) -> pd.DataFrame:
    """One row per user in `user_ids` (all must be eligible with a non-empty payment-free window) -> user_id + NEW_FEATURES.

    `ev`: deduplicated events with user_id, ts, action (whole users only). Also returns the reference columns
    `_recency_days`, `_n_sessions`, `_n_last24h`, `_mean_isg_h`, `_max_isg_h`, used only to check agreement with the 68-feature table.
    """
    ev = ev[ev["user_id"].isin(user_ids)].sort_values(["user_id", "ts"], kind="stable")
    uid, ts = ev["user_id"].to_numpy(), ev["ts"].to_numpy()
    starts = np.r_[0, np.flatnonzero(uid[1:] != uid[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(uid)])
    users = uid[starts]
    ui = np.repeat(np.arange(len(users)), counts)
    rel = ts - np.repeat(ts[starts], counts)
    k_ms, gap_ms = int(K * MS_PER_DAY), session_gap_min * 60_000
    in_win = rel <= k_ms
    n_win = np.bincount(ui[in_win], minlength=len(users))
    if (n_win < min_events).any():
        raise ValueError("a requested user is not eligible (< min_events in the window)")
    rows = in_win & ~np.isin(ev["action"].to_numpy(), exclude_actions)
    u_old, r = ui[rows], rel[rows]
    if len(np.unique(u_old)) != len(users):
        raise ValueError("a requested user has an empty payment-free window")
    n = len(users)
    nw = np.bincount(u_old, minlength=n)
    u = u_old
    last_rel = np.zeros(n)
    np.maximum.at(last_rel, u, r)
    rec_ms = k_ms - last_rel
    rec_days = rec_ms / MS_PER_DAY

    # sessions (identical rule to window_table)
    is_new = np.r_[True, (u[1:] != u[:-1]) | (np.diff(r) > gap_ms)]
    s_start_i = np.flatnonzero(is_new)
    s_end_i = np.r_[s_start_i[1:] - 1, len(r) - 1]
    s_user, s_n = u[s_start_i], np.diff(np.r_[s_start_i, len(r)])
    s_a, s_b = r[s_start_i], r[s_end_i]                       # session start / end (ms since first event)
    s_min = (s_b - s_a) / 60_000
    n_sess = np.bincount(s_user, minlength=n)
    s0 = np.r_[0, np.cumsum(n_sess)[:-1]]
    last = s0 + n_sess - 1
    has_prev = n_sess > 1
    prev = np.where(has_prev, last - 1, last)

    f: dict[str, np.ndarray] = {}
    f["last_session_events"] = s_n[last].astype(float)
    f["last_session_minutes"] = s_min[last]
    f["last_session_share_of_events"] = _div(s_n[last], nw)
    f["last_session_start_hours_before_anchor"] = (k_ms - s_a[last]) / H_MS
    f["gap_before_last_session_hours"] = np.where(has_prev, (s_a[last] - s_b[prev]) / H_MS, 0.0)
    f["last_vs_prev_session_events_delta"] = np.where(has_prev, s_n[last] - s_n[prev], 0).astype(float)
    f["last_vs_prev_session_minutes_delta"] = np.where(has_prev, s_min[last] - s_min[prev], 0.0)

    not_first = np.ones(len(s_user), dtype=bool)
    not_first[s0] = False
    isg = (s_a[1:] - s_b[:-1])[not_first[1:]] / H_MS
    isg_u = s_user[1:][not_first[1:]]
    mean_isg = _div(np.bincount(isg_u, weights=isg, minlength=n), np.bincount(isg_u, minlength=n))
    max_isg = np.zeros(n)
    np.maximum.at(max_isg, isg_u, isg)
    rec_h = rec_ms / H_MS
    f["recency_over_mean_session_gap"] = rec_h / np.maximum(mean_isg, 1.0)
    f["recency_over_max_session_gap"] = rec_h / np.maximum(max_isg, 1.0)
    f["recency_exceeds_max_gap"] = (rec_h > max_isg).astype(float)

    day = r // MS_PER_DAY
    key = np.unique(u * 64 + day)
    ku, kd = key // 64, key % 64
    same = ku[1:] == ku[:-1]
    dg = np.diff(kd)[same]
    mean_dg = _div(np.bincount(ku[1:][same], weights=dg, minlength=n), np.bincount(ku[1:][same], minlength=n))
    f["recency_over_mean_active_day_gap"] = rec_days / np.maximum(mean_dg, 1.0)

    ago = (k_ms - r) / MS_PER_DAY                              # days before the anchor, 0 = at the anchor
    n48 = np.bincount(u[ago < 2], minlength=n)
    f["recent_vs_earlier_rate"] = (n48 / 2 + 0.5) / ((nw - n48) / 5 + 0.5)   # events/day in the last 2 d vs the earlier 5 d
    for j in range(1, 7):
        hi = np.inf if j == 6 else j + 1                       # last bin is closed at the window start (ago == 7 d)
        f[f"events_ago_{j}_{j + 1}d"] = np.bincount(u[(ago >= j) & (ago < hi)], minlength=n).astype(float)

    out = pd.DataFrame({"user_id": users, **f})[["user_id", *NEW_FEATURES]]
    out["_recency_days"], out["_n_sessions"] = rec_days, n_sess
    out["_n_last24h"] = np.bincount(u[ago < 1], minlength=n)
    out["_mean_isg_h"], out["_max_isg_h"] = mean_isg, max_isg
    return out
