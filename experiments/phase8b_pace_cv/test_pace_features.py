"""Leakage / invariance tests for the Phase 8B pace features. Run: .venv\\Scripts\\python.exe -m pytest experiments/phase8b_pace_cv -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from pace_features import NEW_FEATURES, PAYMENT_CODES, pace_table  # noqa: E402

D, MIN, T0 = 86_400_000, 60_000, 1_566_000_000_000


def make(spec):
    rows = []
    for u, days in spec.items():
        for i, d in enumerate(days):
            rows.append((u, int(T0 + d * D), 1 + (u + i) % 6, 1, 1, 1, i))
    return pd.DataFrame(rows, columns=["user_id", "ts", "action", "source", "platform", "item_prefix", "item_num"])


def spec(n=30, seed=1):
    rng = np.random.default_rng(seed)
    return {u: sorted([0.0, *rng.uniform(0, 7, int(rng.integers(5, 40))).tolist(), *rng.uniform(7.01, 60, 5).tolist()]) for u in range(n)}


def feats(ev):
    return pace_table(ev, np.sort(ev["user_id"].unique())).sort_values("user_id", ignore_index=True)


def test_future_events_do_not_change_features():
    ev = make(spec())
    ev2 = ev.copy()
    far = ev2["ts"] > ev2.groupby("user_id")["ts"].transform("min") + 7 * D
    ev2.loc[far, "ts"] += np.random.default_rng(0).integers(1, 20 * D, int(far.sum()))      # rewrite the whole future
    pd.testing.assert_frame_equal(feats(ev), feats(ev2))
    ev3 = pd.concat([ev, make({u: [90.0, 91.0] for u in ev["user_id"].unique()})]).reset_index(drop=True)
    pd.testing.assert_frame_equal(feats(ev), feats(ev3))       # extra far-future events


def test_per_user_time_shift_and_row_order_invariance():
    ev = make(spec())
    sh = ev.copy()
    sh["ts"] += sh["user_id"] * 12_345_678_901
    pd.testing.assert_frame_equal(feats(ev), feats(sh))
    pd.testing.assert_frame_equal(feats(ev), feats(ev.sample(frac=1, random_state=3)))


def test_payment_events_inside_window_are_ignored():
    s = spec()
    ev = make(s)
    ev = ev[~ev["action"].isin(PAYMENT_CODES)]
    first = ev.groupby("user_id")["ts"].transform("min")
    pay = ev.groupby("user_id").head(3).copy()
    pay["action"] = PAYMENT_CODES[0]
    pay["ts"] = (first.loc[pay.index] + 1000).to_numpy()          # inside the window, after the first non-payment event
    pd.testing.assert_frame_equal(feats(ev), feats(pd.concat([ev, pay])))


def test_hand_checked_values():
    # sessions: day0 (3 events within 2 min), day 2 (2 events, 10 min), day 6.5 (4 events within 3 min); anchor = day 7
    t = [0, 1 / 1440, 2 / 1440, 2.0, 2.0 + 10 / 1440, 6.5, 6.5 + 1 / 1440, 6.5 + 2 / 1440, 6.5 + 3 / 1440]
    ev = make({1: t})
    ev["action"] = 1
    r = pace_table(ev, np.array([1])).iloc[0]
    assert r["last_session_events"] == 4 and r["last_session_minutes"] == pytest.approx(3.0)
    assert r["last_session_share_of_events"] == pytest.approx(4 / 9)
    assert r["last_session_start_hours_before_anchor"] == pytest.approx(0.5 * 24)
    assert r["gap_before_last_session_hours"] == pytest.approx((6.5 - 2.0 - 10 / 1440) * 24)
    assert r["last_vs_prev_session_events_delta"] == 2 and r["last_vs_prev_session_minutes_delta"] == pytest.approx(3 - 10)
    assert r["_recency_days"] == pytest.approx(0.5 - 3 / 1440)
    mean_gap = ((2.0 - 2 / 1440) + (6.5 - 2.0 - 10 / 1440)) / 2 * 24
    assert r["recency_over_mean_session_gap"] == pytest.approx((0.5 - 3 / 1440) * 24 / mean_gap)
    assert r["recency_exceeds_max_gap"] == 0.0
    assert r["events_ago_1_2d"] == 0
    assert r["events_ago_4_5d"] == 1 and r["events_ago_5_6d"] == 1      # day-2 pair sits at 4.993 d and 5.0 d before the anchor
    assert r["events_ago_6_7d"] == 3                                    # day-0 trio, bin closed at the window start
    assert r["recent_vs_earlier_rate"] == pytest.approx((4 / 2 + 0.5) / (5 / 5 + 0.5))


def test_single_session_user_has_defined_values():
    ev = make({1: [0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005]})
    r = pace_table(ev, np.array([1])).iloc[0]
    assert r["gap_before_last_session_hours"] == 0 and r["last_vs_prev_session_events_delta"] == 0
    assert np.isfinite(r[NEW_FEATURES].to_numpy(dtype=float)).all()
