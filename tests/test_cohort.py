import numpy as np
import pandas as pd
import pytest

from ednet_risk.data.schema import MS_PER_DAY
from ednet_risk.features.cohort import apply_cohort, dedup_events, user_windows
from ednet_risk.modeling.baselines import evaluate_rule, recency_bucket_table

D = MS_PER_DAY
T0 = 1_550_000_000_000
WINDOW_COLS = ["n_window", "active_days_window", "n_last24h", "recency_days", "last_win_rel"]


def events(spec: dict[int, list[float]]) -> pd.DataFrame:
    """spec: user -> event times in days relative to T0."""
    rows = [(u, int(T0 + d * D)) for u, ds in spec.items() for d in ds]
    return pd.DataFrame(rows, columns=["user_id", "ts"])


BASE = {
    1: [0, 0.1, 0.2, 1.0, 2.0, 2.5, 20.0],   # active in window, returns in (3, 17] -> label 0 for K=3,H=14? 20 > 17 -> label 1
    2: [0, 0.01, 0.02, 0.03, 0.04, 5.0],     # one early session, returns day 5 (K=3,H=14 -> future) -> label 0
    3: [0, 0.01, 0.02, 0.03, 0.04],          # one session, never returns -> label 1, single active day
}


def test_label_and_window_features_k3_h14():
    t = user_windows(events(BASE), K=3, H=14).set_index("user_id")
    assert t.loc[1, "label"] == 1 and t.loc[2, "label"] == 0 and t.loc[3, "label"] == 1
    assert t.loc[1, "n_window"] == 6 and t.loc[1, "active_days_window"] == 3   # days 0,1,2
    assert t.loc[3, "active_days_window"] == 1
    assert t.loc[1, "recency_days"] == pytest.approx(0.5)                       # last window event at 2.5, anchor at 3
    assert t.loc[1, "n_last24h"] == 1                                            # (2, 3]: only 2.5
    assert t.loc[2, "n_future"] == 1


def test_n_after_is_diagnostic_only():
    t = user_windows(events(BASE), K=3, H=14).set_index("user_id")
    assert t.loc[1, "n_after"] == 1 and t.loc[1, "label"] == 1     # returns on day 20, beyond anchor+H = 17
    assert t.loc[3, "n_after"] == 0


def test_no_future_information_in_window_features():
    base = user_windows(events(BASE), K=3, H=14)
    perturbed = {u: [d for d in ds if d <= 3] + [3.5, 4.0, 9.0] for u, ds in BASE.items()}  # rewrite the future
    after = user_windows(events(perturbed), K=3, H=14)
    pd.testing.assert_frame_equal(base[["user_id"] + WINDOW_COLS], after[["user_id"] + WINDOW_COLS])
    assert (after["label"] == 0).all()   # labels did change: future differs, window features did not


def test_label_ignores_window_events_and_beyond_horizon():
    base = user_windows(events(BASE), K=3, H=14).set_index("user_id")
    more_window = {u: ds + [0.5, 0.6] for u, ds in BASE.items()}          # extra events inside the window
    beyond = {u: ds + [30.0, 40.0] for u, ds in BASE.items()}             # extra events past anchor+H
    for spec in (more_window, beyond):
        t = user_windows(events(spec), K=3, H=14).set_index("user_id")
        assert (t["label"] == base["label"]).all()


def test_constant_per_user_shift_changes_nothing_relative():
    base = user_windows(events(BASE), K=7, H=14).set_index("user_id")
    shifted = events(BASE)
    shifted.loc[shifted.user_id == 2, "ts"] += 123 * D + 4567
    t = user_windows(shifted, K=7, H=14).set_index("user_id")
    cols = [c for c in base.columns if c not in ("first_ts", "anchor_ts", "censored")]
    pd.testing.assert_frame_equal(base[cols], t[cols])


def test_censoring_guard_and_funnel():
    spec = {u: ds for u, ds in BASE.items()}
    end = int(T0 + 12 * D)                                   # collection ended at day 12
    t = user_windows(events(spec), K=3, H=14, global_end_ms=end, margin_days=0)
    assert t["censored"].all()                               # anchor(3)+14 = 17 > 12
    elig, f = apply_cohort(t, "all_eligible", min_events=5)
    assert f["eligible"] == 0 and f["excluded_insufficient_followup"] == 3 and f["censored_independent_of_cohort"] == 3
    t2 = user_windows(events(spec), K=3, H=14, global_end_ms=int(T0 + 100 * D), margin_days=7)
    assert not t2["censored"].any()


def test_cohorts():
    t = user_windows(events(BASE), K=3, H=14)
    a, fa = apply_cohort(t, "all_eligible", min_events=5)
    b, fb = apply_cohort(t, "two_active_days", min_events=5)
    assert set(a.user_id) == {1, 2, 3}
    assert set(b.user_id) == {1} and fb["excluded_single_active_day"] == 2
    t_m = user_windows(events({9: [0, 1, 2]}), K=3, H=14)    # only 3 events
    assert apply_cohort(t_m, "all_eligible", 5)[1]["excluded_min_events"] == 1


def test_dedup():
    ev = pd.DataFrame({"user_id": [1, 1, 1], "ts": [5, 5, 6], "action": [1, 1, 1]})
    out, dropped = dedup_events(ev)
    assert dropped == 1 and len(out) == 2


def test_baseline_rule_and_buckets():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    score = y + rng.normal(0, 1, 400)
    r = evaluate_rule(y, score, seed=1, n_boot=50)
    assert r["status"] == "ok" and 0.6 < r["roc_auc"] < 1
    assert r["threshold_on_validation"]["test_n"] == 200
    assert evaluate_rule(np.array([0] * 50 + [1] * 3), np.arange(53.0))["status"] == "insufficient_class_counts"
    t = user_windows(events(BASE), K=3, H=14)
    assert sum(b["users"] for b in recency_bucket_table(t)) == 3
