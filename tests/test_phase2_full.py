import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from ednet_risk.data.schema import MS_PER_DAY
from ednet_risk.features.cohort import dedup_events, user_windows
from ednet_risk.pipeline.phase2_full import K_GRID, H_GRID, censor, scan_shards

T0 = 1_566_000_000_000


def _events(rng, users):
    rows = []
    for u in users:
        n = int(rng.integers(3, 40))
        t = np.sort(rng.exponential(6, n)) * MS_PER_DAY
        rows += [(u, int(T0 + x), 1) for x in t]
    df = pd.DataFrame(rows, columns=["user_id", "ts", "action"])
    return pd.concat([df, df.iloc[:5]], ignore_index=True)   # a few exact duplicates


def test_sharded_scan_equals_one_shot(tmp_path):
    rng = np.random.default_rng(0)
    a, b = _events(rng, range(0, 30)), _events(rng, range(30, 60))   # users never span shards
    a.to_parquet(tmp_path / "chunk_0000.events.parquet")
    b.to_parquet(tmp_path / "chunk_0001.events.parquet")
    s = scan_shards(tmp_path, m=5)

    whole, _ = dedup_events(pd.concat([a, b], ignore_index=True))
    for K in K_GRID:
        for H in H_GRID:
            exp = user_windows(whole[["user_id", "ts"]], K, H).sort_values("user_id", ignore_index=True)
            got = s["tables"][(K, H)].sort_values("user_id", ignore_index=True)
            assert_frame_equal(got, exp)
    assert s["users"] == 60 and s["g_max"] == int(whole["ts"].max())
    assert s["dedup"]["raw_events"] - s["dedup"]["deduplicated_events"] == 10


def test_post_hoc_censoring_equals_in_function_censoring():
    rng = np.random.default_rng(1)
    ev = _events(rng, range(40))
    ev, _ = dedup_events(ev)
    g_end = int(ev["ts"].max())
    base = user_windows(ev[["user_id", "ts"]], 7, 14)
    for margin in (0.0, 7.0, 30.0):
        exp = user_windows(ev[["user_id", "ts"]], 7, 14, g_end, margin)
        assert_frame_equal(censor(base, 14, g_end, margin), exp)
    assert not censor(base, 14, g_end, None)["censored"].any()
