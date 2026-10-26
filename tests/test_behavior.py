import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ednet_risk.data.schema import MS_PER_DAY
from ednet_risk.features.behavior import window_table
from ednet_risk.features.cohort import user_windows
from ednet_risk.features.splits import assign_splits

D, MIN = MS_PER_DAY, 60_000
T0 = 1_566_000_000_000
LABEL_INPUTS = {"label", "n_future", "n_after", "anchor_ts", "first_ts"}


def make_events(spec: dict[int, list[float]], seed: int = 0) -> pd.DataFrame:
    """spec: user -> event times in days from T0. Other columns are random but valid."""
    rows = []
    for u, days in spec.items():
        for d in days:
            h = (u * 7919 + int(round(d * 1_000_000)) + seed) % 1_000_003    # attributes depend only on (user, time)
            rows.append((u, int(T0 + d * D), 1 + h % 13, h % 9, 1 + h % 2, 1 + h % 7, h % 500))
    return pd.DataFrame(rows, columns=["user_id", "ts", "action", "source", "platform", "item_prefix", "item_num"])


def random_spec(n_users=40, seed=3):
    rng = np.random.default_rng(seed)
    return {u: sorted(rng.exponential(6, int(rng.integers(3, 60))).tolist()) for u in range(n_users)}


def test_hand_checked_features():
    # user 1: session A = 3 events in 2 min on day 0, session B = 2 events on day 2 (one 10-min session), then 1 event day 20
    t = [0, 1 / 1440, 2 / 1440, 2.0, 2.0 + 10 / 1440, 20.0]
    ev = make_events({1: t})
    ev["action"] = [1, 2, 2, 1, 3, 1]
    feats, labels = window_table(ev, K=7, H=30, min_events=5)
    r = feats.iloc[0]
    assert r["n_events"] == 5 and r["n_active_days"] == 2 and r["n_sessions"] == 2
    assert r["max_session_events"] == 3 and r["first_session_events"] == 3 and r["first_session_minutes"] == pytest.approx(2.0)
    assert r["mean_session_minutes"] == pytest.approx((2.0 + 10.0) / 2)
    assert r["active_minutes"] == pytest.approx(12.0)                       # 2 + 10 minutes inside sessions
    assert r["max_gap_between_active_days"] == 2 and r["max_events_in_a_day"] == 3
    assert r["n_enter"] == 2 and r["n_respond"] == 2 and r["n_submit"] == 1
    assert r["recency_days"] == pytest.approx(7 - (2 + 10 / 1440))
    assert r["max_intersession_gap_hours"] == pytest.approx((2 - 2 / 1440) * 24)
    # the day-20 event is label input only
    assert labels.iloc[0]["n_future"] == 1 and labels.iloc[0]["label"] == 0
    assert not LABEL_INPUTS & set(feats.columns)


def test_agrees_with_verified_phase2_definitions():
    ev = make_events(random_spec())
    feats, labels = window_table(ev, 7, 30, min_events=5)
    uw = user_windows(ev[["user_id", "ts"]], 7, 30).set_index("user_id").loc[labels["user_id"]]
    assert (feats["n_events"].to_numpy() == uw["n_window"].to_numpy()).all()
    assert (labels["active_days_window"].to_numpy() == uw["active_days_window"].to_numpy()).all()
    assert (feats["n_active_days"].to_numpy() == uw["active_days_window"].to_numpy()).all()
    assert (feats["n_last24h"].to_numpy() == uw["n_last24h"].to_numpy()).all()
    assert np.allclose(feats["recency_days"], uw["recency_days"])
    assert (labels["label"].to_numpy() == uw["label"].to_numpy()).all()
    assert (labels["n_future"].to_numpy() == uw["n_future"].to_numpy()).all()
    assert (uw["n_window"] >= 5).all()


def test_no_future_information_in_features():
    # users whose first event is in the window, so rewriting the future cannot change the time origin
    spec = random_spec()
    # the window is [first, first + 7 d]; rewrite everything after it: same window events, different future
    win = {u: [d for d in ds if d - ds[0] <= 7] for u, ds in spec.items()}
    rewritten = {u: w + [w[0] + x for x in (7.5, 9.0, 40.0, 80.0)] for u, w in win.items()}
    ev2 = make_events(rewritten)
    ev1 = make_events(win)
    f1, l1 = window_table(ev1, 7, 30, 5)
    f2, l2 = window_table(ev2, 7, 30, 5)
    assert_frame_equal(f1, f2)                                  # features unchanged by the future
    assert (l1["label"] == 1).all() and (l2["label"] == 0).all()   # labels did change


def test_events_past_the_horizon_do_not_change_label():
    spec = random_spec()
    a = window_table(make_events(spec), 7, 30, 5)[1]
    b = window_table(make_events({u: ds + [100.0, 200.0] for u, ds in spec.items()}), 7, 30, 5)[1]
    assert (a.set_index("user_id")["label"] == b.set_index("user_id")["label"]).all()


def test_constant_per_user_shift_changes_nothing():
    spec = random_spec()
    ev = make_events(spec)
    shifted = ev.copy()
    shifted.loc[shifted.user_id % 2 == 0, "ts"] += 123 * D + 4567
    assert_frame_equal(window_table(ev, 7, 30, 5)[0], window_table(shifted, 7, 30, 5)[0])


def test_shard_independence_and_row_order():
    ev = make_events(random_spec())
    whole, lw = window_table(ev, 7, 30, 5)
    parts = [window_table(ev[ev.user_id < 20], 7, 30, 5), window_table(ev[ev.user_id >= 20], 7, 30, 5)]
    assert_frame_equal(whole, pd.concat([p[0] for p in parts], ignore_index=True))
    assert_frame_equal(lw, pd.concat([p[1] for p in parts], ignore_index=True))
    shuffled = ev.sample(frac=1, random_state=1)
    assert_frame_equal(whole, window_table(shuffled, 7, 30, 5)[0])   # input row order does not matter


def test_numeric_validity_and_ranges():
    feats, _ = window_table(make_events(random_spec(80)), 7, 30, 5)
    x = feats.drop(columns="user_id")
    assert np.isfinite(x.to_numpy(dtype=float)).all()
    assert (x["trend_second_vs_first"].between(-1, 1)).all() and (x.filter(like="share_").to_numpy() <= 1 + 1e-9).all()
    assert (x["n_sessions"] >= 1).all() and (x["n_active_days"] >= 1).all()
    assert (x["recency_days"].between(0, 7)).all()


PAY = (10, 11, 12)   # pay, refund, enroll_coupon codes


def _with_payments():
    ev = make_events(random_spec(60, seed=9))
    ev.loc[ev.action.isin(PAY), "action"] = 2              # start with no payment rows ...
    first = ev.groupby("user_id")["ts"].transform("min")
    later = (ev.ts != first) & (ev.user_id % 3 == 0) & (ev.groupby("user_id").cumcount() % 4 == 1)
    ev.loc[later, "action"] = 10                           # ... then make some non-first events payments
    return ev


def test_excluding_actions_equals_removing_those_rows_and_keeps_cohort_and_labels():
    ev = _with_payments()
    assert (ev.action == 10).sum() > 20
    f_ex, l_ex = window_table(ev, 7, 30, 5, exclude_actions=PAY)
    f_all, l_all = window_table(ev, 7, 30, 5)
    assert_frame_equal(l_ex, l_all)                         # same users, anchors, windows and labels
    assert (f_ex["user_id"].to_numpy() == f_all["user_id"].to_numpy()).all()
    assert (f_ex[["n_pay", "n_refund", "n_enroll_coupon", "n_payment_events"]] == 0).all().all()
    assert (f_all["n_pay"] > 0).any() and (f_ex["n_events"] <= f_all["n_events"]).all()
    assert (f_ex["n_events"] < f_all["n_events"]).any()
    # users with a payment inside their window: manual recomputation without those rows must match
    nopay = ev[~ev.action.isin(PAY)]
    f_ref, _ = window_table(nopay, 7, 30, 1)                # first event is never a payment here, so the window is unchanged
    f_ref = f_ref.set_index("user_id").loc[f_ex["user_id"]].reset_index()
    assert_frame_equal(f_ex, f_ref.astype(f_ex.dtypes.to_dict()), check_exact=False)


def test_excluding_nothing_is_the_default():
    ev = _with_payments()
    assert_frame_equal(window_table(ev, 7, 30, 5)[0], window_table(ev, 7, 30, 5, exclude_actions=())[0])


def test_user_with_only_excluded_window_events_gets_an_empty_window_row():
    ev = make_events({1: [0, 0.1, 0.2, 0.3, 0.4, 0.5], **{u: [0, 0.2, 0.4, 0.6, 1.0, 9.0] for u in (2, 3)}})
    ev.loc[ev.user_id == 1, "action"] = 10
    ev.loc[ev.user_id == 2, "action"] = 2
    ev.loc[ev.user_id == 3, "action"] = 2
    f, l = window_table(ev, 7, 30, 5, exclude_actions=PAY)
    assert list(l["user_id"]) == [1, 2, 3] and list(f["user_id"]) == [1, 2, 3]       # cohort unchanged, order kept
    r = f.set_index("user_id")
    assert r.loc[1, "n_events"] == 0 and r.loc[1, "recency_days"] == 7 and r.loc[1, "n_sessions"] == 0
    assert r.loc[2, "n_events"] == 5 and r.loc[2, "n_sessions"] >= 1
    only = make_events({1: [0, 0.1, 0.2, 0.3, 0.4, 0.5]})
    only["action"] = 10
    with pytest.raises(ValueError):
        window_table(only, 7, 30, 5, exclude_actions=PAY)


def test_no_users_returns_empty_frames():
    f, l = window_table(make_events({1: [0, 1, 2]}), 7, 30, 5)
    assert len(f) == 0 and len(l) == 0


def _cohort(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.random(n) < 0.6
    prim = rng.random(n) < 0.3
    return pd.DataFrame({"user_id": np.arange(n) * 7 + 11, "label": label.astype(int), "in_primary": prim, "in_secondary": np.ones(n, bool)})


FR = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_splits_user_level_stratified_nested_deterministic():
    c = _cohort()
    s = assign_splits(c, FR, 42)
    assert s.notna().all() and c["user_id"].is_unique
    c["split"] = s
    for flag in ("in_primary", "in_secondary"):
        sub = c[c[flag]]
        frac = sub["split"].value_counts(normalize=True)
        assert all(abs(frac[k] - v) < 0.01 for k, v in FR.items())
        rates = sub.groupby("split")["label"].mean()
        assert rates.max() - rates.min() < 0.02                       # stratified
    # primary users' split is whatever they got once: one column, so it is the same in both cohorts by construction;
    # and a different row order gives the identical assignment
    perm = c.sample(frac=1, random_state=5).drop(columns="split")
    s2 = assign_splits(perm, FR, 42)
    assert (s2.sort_index() == s.sort_index()).all()
    assert (assign_splits(c.drop(columns="split"), FR, 7) != s).any()   # seed matters


def test_splits_reject_duplicate_users():
    c = _cohort(100)
    c.loc[1, "user_id"] = c.loc[0, "user_id"]
    with pytest.raises(AssertionError):
        assign_splits(c, FR, 1)
