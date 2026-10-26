import zipfile

import numpy as np
import pandas as pd
import pytest

from ednet_risk.data import archive, schema
from ednet_risk.data.events import compact_events
from ednet_risk.data.verify import Accumulator
from ednet_risk.pipeline.event_cache import build_cache, load_events


def test_list_entries_ignores_dirs_and_non_users(synthetic_zip):
    entries = archive.list_user_entries(synthetic_zip)
    assert [u for u, _ in entries] == [1, 2, 3, 4, 5, 6]


def test_sampling_is_reproducible_and_sorted(synthetic_zip):
    entries = archive.list_user_entries(synthetic_zip)
    a = archive.sample_entries(entries, 3, seed=7)
    assert a == archive.sample_entries(entries, 3, seed=7)
    assert a == sorted(a) and len(set(a)) == 3
    assert archive.sample_entries(entries, 99, seed=1) == entries


@pytest.mark.parametrize("uid,issue", [(1, None), (3, "empty_file"), (4, "header_mismatch")])
def test_read_user_issues(synthetic_zip, uid, issue):
    with zipfile.ZipFile(synthetic_zip) as zf:
        df, got = archive.read_user(zf, f"KT4/u{uid}.csv")
    assert got == issue
    assert (df is None) == (issue is not None)


def test_compact_events_encoding_and_sorting(synthetic_zip):
    with zipfile.ZipFile(synthetic_zip) as zf:
        df, _ = archive.read_user(zf, "KT4/u2.csv")
    c = compact_events(2, df)
    assert c["ts"].is_monotonic_increasing
    assert c["action"].dtype == np.int8
    assert (c["action"] == -1).sum() == 1          # weird_action unseen
    assert (c["source"] == -1).sum() == 1          # newsource unseen
    assert (c["platform"] == -1).sum() == 1        # tablet unseen
    assert set(c["item_prefix"]) <= {schema.ITEM_PREFIXES.index("b") + 1, schema.ITEM_PREFIXES.index("q") + 1, -1}


def test_missing_values_encode_as_zero(synthetic_zip):
    with zipfile.ZipFile(synthetic_zip) as zf:
        df, _ = archive.read_user(zf, "KT4/u6.csv")
    c = compact_events(6, df)
    assert c["source"].iloc[0] == 0 and c["platform"].iloc[0] == 0


def test_accumulator_flags_data_problems(synthetic_zip):
    acc = Accumulator()
    with zipfile.ZipFile(synthetic_zip) as zf:
        for uid, name in archive.list_user_entries(synthetic_zip):
            df, issue = archive.read_user(zf, name)
            acc.update(uid, df, issue, compact_events(uid, df) if df is not None else None)
    c = acc.c
    assert c["users"] == 6 and c["users_empty_file"] == 1 and c["users_header_mismatch"] == 1
    assert c["users_unsorted"] == 1 and c["duplicate_rows"] == 1
    assert c["bad_timestamps"] == 1 and c["users_bad_timestamp"] == 1
    assert c["respond_missing_answer"] == 1
    assert c["unseen_action_type"] == 1 and c["unseen_source"] == 1 and c["unseen_platform"] == 1


def test_missingness_by_action_and_duplicate_profile(synthetic_zip, tmp_path):
    from ednet_risk.data.verify import missing_by_action

    acc = Accumulator()
    with zipfile.ZipFile(synthetic_zip) as zf:
        for uid, name in archive.list_user_entries(synthetic_zip):
            df, issue = archive.read_user(zf, name)
            acc.update(uid, df, issue, compact_events(uid, df) if df is not None else None)
    m = missing_by_action(acc)
    assert m["user_answer"]["respond"]["null"] == 1 and m["user_answer"]["respond"]["kind"] == "partial"
    assert m["user_answer"]["enter"]["kind"] == "structural"       # answers only exist on respond rows
    assert m["cursor_time"]["enter"]["kind"] == "structural"
    assert acc.dup_by_action == {"enter": 1}
    assert acc.c["key_duplicate_rows"] == 1


def test_build_cache_report_and_resume(synthetic_zip, tmp_path):
    entries = archive.list_user_entries(synthetic_zip)
    report = build_cache(synthetic_zip, entries, tmp_path / "a", chunk_size=2)
    summary = pd.read_parquet(tmp_path / "a" / "user_summary.parquet")
    assert len(summary) == 6
    row1 = summary[summary.user_id == 1].iloc[0]
    assert row1.n_events == 5 and row1.active_days == 3 and row1.n_respond == 2
    assert summary[summary.user_id == 3].iloc[0].issue == "empty_file"
    assert report["counts"]["events_valid"] == len(load_events(tmp_path / "a"))
    assert "clock_evidence" in report

    # chunking must not change results; re-running must reuse finished chunks
    report_b = build_cache(synthetic_zip, entries, tmp_path / "b", chunk_size=100)
    assert report["counts"] == report_b["counts"] and report["vocab"] == report_b["vocab"]
    mtime = (tmp_path / "a" / "chunk_0000.acc.json").stat().st_mtime_ns
    build_cache(synthetic_zip, entries, tmp_path / "a", chunk_size=2)
    assert (tmp_path / "a" / "chunk_0000.acc.json").stat().st_mtime_ns == mtime


def test_parallel_matches_serial(synthetic_zip, tmp_path):
    entries = archive.list_user_entries(synthetic_zip)
    serial = build_cache(synthetic_zip, entries, tmp_path / "s", chunk_size=2, workers=1)
    parallel = build_cache(synthetic_zip, entries, tmp_path / "p", chunk_size=2, workers=2)
    assert serial["counts"] == parallel["counts"]


def test_clock_evidence_fields(synthetic_zip, tmp_path):
    entries = archive.list_user_entries(synthetic_zip)
    ev = build_cache(synthetic_zip, entries, tmp_path, chunk_size=10)["clock_evidence"]
    assert ev["share_first_before_documented_start"] == 0.0   # synthetic T0 is 2018-10-20, after the documented start
    assert ev["first_ts_min"] == "2018-10-20"
    assert 0 < ev["share_last_within_7d_of_max"] <= 1
