"""Per-user behavioural features from the first K days (the observation window) and the future-inactivity label.

Leakage contract (tested): every feature uses only events with `ts <= anchor = first_event + K days`. The label inputs
(`n_future`, `n_after`) are returned in a SEPARATE frame and never enter the feature frame. All time is relative to the
user's own first event; no hour-of-day / calendar feature is computed (shifted timestamps; see config). Input is the
deduplicated event cache for a set of whole users (users never span shards).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import ACTIONS, MS_PER_DAY, SOURCES

ITEM_KEY = 100_000_000_000   # > any prefix*1e10 + item_num; lets (user, item) pairs be packed in one int64
PREFIX_B, PREFIX_Q, PREFIX_L, PREFIX_E = 1, 2, 3, 4   # codes from schema.ITEM_PREFIXES
PAYMENT_ACTIONS = ("pay", "refund", "enroll_coupon")
MAIN_ACTIONS = [a for a in ACTIONS if a not in PAYMENT_ACTIONS]


def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)


def _count(idx: np.ndarray, n: int, mask: np.ndarray | None = None) -> np.ndarray:
    return np.bincount(idx if mask is None else idx[mask], minlength=n)


def window_table(ev: pd.DataFrame, K: int, H: int, min_events: int, session_gap_min: float = 30.0,
                 exclude_actions: tuple[int, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, labels) for users with >= `min_events` events in the window.

    `ev` columns: user_id, ts, action, source, platform, item_prefix, item_num (rows already deduplicated).
    features: user_id + numeric columns (see FEATURE_GROUPS in the pipeline). labels: user_id, first_ts, anchor_ts,
    n_window, active_days_window, n_future, n_after, label (1 = no event in (anchor, anchor+H]).

    `exclude_actions` (ablation only): action codes whose rows are left out of the FEATURES. Cohort, anchor, window and
    labels are still computed from all events, so the same users, labels and splits come out.
    """
    ev = ev.sort_values(["user_id", "ts"], kind="stable")
    uid, ts = ev["user_id"].to_numpy(), ev["ts"].to_numpy()
    starts = np.r_[0, np.flatnonzero(uid[1:] != uid[:-1]) + 1]
    users, counts = uid[starts], np.diff(np.r_[starts, len(uid)])
    nu = len(users)
    ui = np.repeat(np.arange(nu), counts)
    rel = ts - np.repeat(ts[starts], counts)
    k_ms, h_ms, gap_ms = int(K * MS_PER_DAY), int(H * MS_PER_DAY), session_gap_min * 60_000
    in_win = rel <= k_ms

    n_window = _count(ui, nu, in_win)
    n_future = _count(ui, nu, (rel > k_ms) & (rel <= k_ms + h_ms))
    n_after = _count(ui, nu, rel > k_ms + h_ms)
    day_all = rel // MS_PER_DAY
    active_days = np.bincount(np.unique(ui[in_win] * 64 + day_all[in_win]) // 64, minlength=nu)

    keep = n_window >= min_events
    labels = pd.DataFrame({
        "user_id": users, "first_ts": ts[starts], "anchor_ts": ts[starts] + k_ms, "n_window": n_window,
        "active_days_window": active_days, "n_future": n_future, "n_after": n_after,
        "label": (n_future == 0).astype(np.int8)})[keep].reset_index(drop=True)
    if not keep.any():
        return pd.DataFrame({"user_id": np.array([], dtype=users.dtype)}), labels

    # ---- window rows of kept users only (everything below sees ts <= anchor and nothing else) ----
    new_id = np.cumsum(keep) - 1
    rows = in_win & keep[ui]
    n = int(keep.sum())
    if exclude_actions:
        rows &= ~np.isin(ev["action"].to_numpy(), exclude_actions)
        left = np.bincount(new_id[ui[rows]], minlength=n)
        if (left == 0).any():
            # eligible users whose whole window consists of excluded events keep their place (cohort unchanged) with an
            # empty-window feature row: all counts 0, recency = K (no remaining event in the window)
            empty = users[keep][left == 0]
            if len(empty) == n:
                raise ValueError("every kept user has an empty window after excluding actions")
            f_rest, _ = window_table(ev[~ev["user_id"].isin(empty)], K, H, min_events, session_gap_min, exclude_actions)
            f_empty = pd.DataFrame(0.0, index=range(len(empty)), columns=f_rest.columns)
            f_empty["user_id"] = empty
            f_empty["recency_days"] = float(K)
            feats = pd.concat([f_rest, f_empty.astype(f_rest.dtypes.to_dict())], ignore_index=True)
            return feats.sort_values("user_id", ignore_index=True), labels
    u = new_id[ui[rows]]
    r = rel[rows]
    act, src, plat = (ev[c].to_numpy()[rows] for c in ("action", "source", "platform"))
    pref, num = ev["item_prefix"].to_numpy()[rows], ev["item_num"].to_numpy()[rows]
    day = r // MS_PER_DAY
    nw = np.bincount(u, minlength=n)                  # = n_window[keep] unless actions are excluded
    f: dict[str, np.ndarray] = {}
    key, cnt = np.unique(u * 64 + day, return_counts=True)   # (user, day) pairs
    ku, kd = key // 64, key % 64

    # volume, intensity
    f["n_events"] = nw
    f["n_active_days"] = np.bincount(ku, minlength=n)
    f["events_per_active_day"] = _div(nw, f["n_active_days"])
    last_rel = np.zeros(n)
    np.maximum.at(last_rel, u, r)
    f["recency_days"] = (k_ms - last_rel) / MS_PER_DAY            # same definition as the recency baseline (= K - window span)
    f["n_last24h"] = _count(u, n, r > k_ms - MS_PER_DAY)
    f["n_last72h"] = _count(u, n, r > k_ms - 3 * MS_PER_DAY)
    f["share_last72h"] = _div(f["n_last72h"], nw)
    n_first_half = _count(u, n, r <= k_ms / 2)
    f["n_first_half"], f["n_second_half"] = n_first_half, nw - n_first_half
    f["trend_second_vs_first"] = _div(f["n_second_half"] - f["n_first_half"], nw)   # in [-1, 1]
    f["n_day0"] = _count(u, n, day == 0)

    # per-day structure
    first_k = np.r_[0, np.flatnonzero(ku[1:] != ku[:-1]) + 1]
    f["max_events_in_a_day"] = np.maximum.reduceat(cnt, first_k)
    f["active_days_first_half"] = np.bincount(ku[kd <= (K - 1) // 2], minlength=n)
    f["active_days_last3d"] = np.bincount(ku[kd >= K - 3], minlength=n)
    same = ku[1:] == ku[:-1]
    dgap = np.diff(kd)[same]
    gmax = np.zeros(n)
    np.maximum.at(gmax, ku[1:][same], dgap)
    f["max_gap_between_active_days"] = gmax          # 0 when only one active day (n_active_days disambiguates)
    f["mean_gap_between_active_days"] = _div(np.bincount(ku[1:][same], weights=dgap, minlength=n), np.bincount(ku[1:][same], minlength=n))

    # sessions: a new session starts after a gap > session_gap_min within the window
    is_new = np.r_[True, (u[1:] != u[:-1]) | (np.diff(r) > gap_ms)]
    sid = np.cumsum(is_new) - 1
    s_start_i = np.flatnonzero(is_new)
    s_end_i = np.r_[s_start_i[1:] - 1, len(r) - 1]
    s_user, s_n = u[s_start_i], np.diff(np.r_[s_start_i, len(r)])
    s_dur_min = (r[s_end_i] - r[s_start_i]) / 60_000
    n_sess = np.bincount(s_user, minlength=n)
    s0 = np.r_[0, np.cumsum(n_sess)[:-1]]
    f["n_sessions"] = n_sess
    f["events_per_session"] = _div(nw, n_sess)
    f["max_session_events"] = np.maximum.reduceat(s_n, s0)
    f["mean_session_minutes"] = _div(np.bincount(s_user, weights=s_dur_min, minlength=n), n_sess)
    f["max_session_minutes"] = np.maximum.reduceat(s_dur_min, s0)
    f["first_session_events"] = s_n[s0]
    f["first_session_minutes"] = s_dur_min[s0]
    cont = ~is_new[1:]                                  # consecutive events inside one session
    f["active_minutes"] = np.bincount(u[1:][cont], weights=np.diff(r)[cont], minlength=n) / 60_000
    not_first_s = np.ones(len(s_user), dtype=bool)
    not_first_s[s0] = False
    isg = (r[s_start_i][1:] - r[s_end_i][:-1])[not_first_s[1:]] / 3_600_000    # hours between sessions
    isg_u = s_user[1:][not_first_s[1:]]
    ismax = np.zeros(n)
    np.maximum.at(ismax, isg_u, isg)
    f["max_intersession_gap_hours"] = ismax             # 0 when a single session (n_sessions disambiguates)
    f["mean_intersession_gap_hours"] = _div(np.bincount(isg_u, weights=isg, minlength=n), np.bincount(isg_u, minlength=n))

    # interaction types (counts and shares)
    for i, a in enumerate(ACTIONS, start=1):
        c = _count(u, n, act == i)
        f[f"n_{a}"] = c
        if a not in PAYMENT_ACTIONS:
            f[f"share_{a}"] = _div(c, nw)
    f["n_payment_events"] = sum(f[f"n_{a}"] for a in PAYMENT_ACTIONS)
    for i, s in enumerate(SOURCES, start=1):
        f[f"share_src_{s}"] = _div(_count(u, n, src == i), nw)
    f["share_platform_web"] = _div(_count(u, n, plat == 2), nw)
    f["uses_both_platforms"] = ((_count(u, n, plat == 1) > 0) & (_count(u, n, plat == 2) > 0)).astype(np.int8)
    for name, code in (("bundle", PREFIX_B), ("question", PREFIX_Q), ("lecture", PREFIX_L), ("explanation", PREFIX_E)):
        f[f"share_item_{name}"] = _div(_count(u, n, pref == code), nw)
    f["respond_per_enter"] = _div(f["n_respond"], f["n_enter"])
    f["submit_per_enter"] = _div(f["n_submit"], f["n_enter"])
    f["quit_per_enter"] = _div(f["n_quit"], f["n_enter"])
    f["erase_per_respond"] = _div(f["n_erase_choice"], f["n_respond"])

    # content breadth
    item = pref.astype(np.int64) * 10_000_000_000 + num.astype(np.int64)
    pair = np.unique(u.astype(np.int64) * ITEM_KEY + item)
    f["n_distinct_items"] = np.bincount(pair // ITEM_KEY, minlength=n)
    f["item_revisit_ratio"] = 1.0 - _div(f["n_distinct_items"], nw)
    for name, code in (("question", PREFIX_Q), ("lecture", PREFIX_L)):
        p = np.unique(u[pref == code].astype(np.int64) * ITEM_KEY + item[pref == code])
        f[f"n_distinct_{name}s"] = np.bincount(p // ITEM_KEY, minlength=n)

    feats = pd.DataFrame({"user_id": users[keep], **f})
    return feats, labels


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c != "user_id"]
