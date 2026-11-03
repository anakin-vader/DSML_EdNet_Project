import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ednet_risk.app_support import inference, reports
from ednet_risk.app_support.inference import (MODEL_ORDER, ModelsUnavailable, load_models, predict_all, prepare, read_upload, synthetic_student)
from ednet_risk.config import PROJECT_ROOT, data_dir
from ednet_risk.data.schema import COLUMNS, MS_PER_DAY
from ednet_risk.modeling.predict import predict

APP = PROJECT_ROOT / "app"
FROZEN = json.loads((PROJECT_ROOT / "reports" / "phase4_validation" / "frozen_final.json").read_text(encoding="utf-8"))
HAVE_MODELS = (PROJECT_ROOT / "models" / "final" / "manifest.json").exists()
HAVE_FEATURES = (data_dir() / "features_nopay" / "features.parquet").exists()
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="model artifacts are local (git-ignored)")
T0 = 1_565_000_000_000


def csv_bytes(rows, header=COLUMNS) -> bytes:
    return pd.DataFrame(rows, columns=header).to_csv(index=False).encode()


def good_rows(days=(0, 1, 2), per_day=4):
    return [[T0 + d * MS_PER_DAY + i * 20_000, a, f"q{100 + i}", None, "sprint", None, "mobile"]
            for d in days for i, a in enumerate(["enter", "respond", "submit", "quit"][:per_day])]


# ------------------------------------------------------------------------------------------------ report loading
def test_all_reports_load_and_overview_numbers_are_the_verified_ones():
    for key in reports.FILES:
        assert isinstance(reports.load_report(key), dict)
    o = reports.overview_numbers()
    assert (o["students"], o["events"], o["primary"], o["positives"], o["negatives"]) == (297_915, 131_441_538, 47_139, 21_461, 25_678)
    assert [s[1] for s in o["funnel"]] == [297_915, 288_322, 50_017, 47_139]
    v = reports.validation_table()
    assert set(v) == {"hist_gb", "random_forest", "logreg", "recency"} and 0.7 < v["hist_gb"]["pr_auc"] < 0.8


def test_missing_report_raises_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(reports, "REPORTS", tmp_path)
    with pytest.raises(reports.ReportMissing):
        reports.load_report("test")


# ------------------------------------------------------------------------------------------------ upload validation
def test_valid_upload_passes():
    up = read_upload(csv_bytes(good_rows()))
    assert up.df is not None and not up.errors


@pytest.mark.parametrize("data,needle", [
    (b"", "empty"),
    (b"timestamp,action_type\n1,enter\n", "Header must be exactly"),
    (csv_bytes([[T0, "dance", "q1", None, "sprint", None, "mobile"]]), "Unknown action_type"),
    (csv_bytes([["not-a-number", "enter", "q1", None, "sprint", None, "mobile"]]), "non-numeric"),
    (csv_bytes([[1_565_000_000, "enter", "q1", None, "sprint", None, "mobile"]]), "plausible epoch-millisecond"),
    (csv_bytes([], COLUMNS), "no events"),
    (b"\xff\xfe\x00bad", ""),
])
def test_invalid_uploads_give_clear_errors(data, needle):
    up = read_upload(data)
    assert up.df is None and up.errors and needle.lower() in " ".join(up.errors).lower()


def test_unknown_source_is_only_a_warning():
    rows = good_rows()
    rows[0][4] = "weird_source"
    up = read_upload(csv_bytes(rows))
    assert up.df is not None and any("source" in w for w in up.warnings)


# ------------------------------------------------------------------------------------------------ eligibility / features
def test_eligibility_rules_match_the_training_cohort():
    ok = prepare(read_upload(csv_bytes(good_rows(days=(0, 1, 2)))).df, FROZEN)
    assert ok.eligible and ok.features.shape == (1, 68) and list(ok.features.columns) == FROZEN["feature_names"]
    one_day = prepare(read_upload(csv_bytes(good_rows(days=(0,), per_day=4) + good_rows(days=(0,), per_day=4))).df, FROZEN)
    assert not one_day.eligible and any("active day" in r for r in one_day.reasons)
    few = prepare(read_upload(csv_bytes(good_rows(days=(0, 1), per_day=2)[:3] + [])).df, FROZEN)
    assert not few.eligible and any("event" in r for r in few.reasons)
    unconfirmed = prepare(read_upload(csv_bytes(good_rows())).df, FROZEN, window_complete=False)
    assert not unconfirmed.eligible and any("confirm" in r for r in unconfirmed.reasons)


def test_events_after_the_window_are_ignored_and_payments_excluded():
    rows = good_rows(days=(0, 1, 2)) + [[T0 + 20 * MS_PER_DAY, "enter", "b1", None, "sprint", None, "mobile"]]
    rows += [[T0 + 5_000, "pay", "p1", None, None, None, None], [T0 + 6_000, "pay", "p2", None, None, None, None]]
    prep = prepare(read_upload(csv_bytes(rows)).df, FROZEN)
    assert prep.indicators["events_after_anchor_ignored"] == 1 and prep.indicators["payment_events_ignored"] == 2
    assert prep.indicators["learning_events_in_window"] == 12
    assert any("ignored" in w for w in prep.warnings)
    only_pay = [[T0 + i * 1000, "pay", f"p{i}", None, None, None, None] for i in range(6)] + \
               [[T0 + MS_PER_DAY + i * 1000, "pay", f"p{i}", None, None, None, None] for i in range(6)]
    p2 = prepare(read_upload(csv_bytes(only_pay)).df, FROZEN)
    assert not p2.eligible and any("payment" in r for r in p2.reasons)


def test_synthetic_students_follow_the_format_and_differ_by_profile():
    s, f = synthetic_student("steady", 11), synthetic_student("fading", 11)
    assert list(s.columns) == COLUMNS and len(s) > len(f) > 10
    assert read_upload(s.to_csv(index=False).encode()).df is not None
    assert (synthetic_student("steady", 3).equals(synthetic_student("steady", 3)))       # deterministic


# ------------------------------------------------------------------------------------------------ frozen models
@needs_models
def test_models_load_with_hash_check_and_refuse_a_tampered_file(monkeypatch):
    m = load_models()
    assert set(m["bundles"]) == set(MODEL_ORDER) and m["frozen"]["primary_model"] == "hist_gb"
    import ednet_risk.pipeline.phase4_train as t
    monkeypatch.setattr(t, "sha256", lambda p: "0" * 64)
    with pytest.raises(ModelsUnavailable):
        load_models()


@needs_models
def test_missing_model_directory_raises_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "PROJECT_ROOT", tmp_path)
    (tmp_path / "reports" / "phase4_validation").mkdir(parents=True)
    (tmp_path / "reports" / "phase4_validation" / "frozen_final.json").write_text("{}")
    with pytest.raises(ModelsUnavailable, match="models/final"):
        load_models()


@needs_models
def test_dashboard_prediction_equals_direct_bundle_inference():
    models = load_models()
    prep = prepare(synthetic_student("steady", 11), FROZEN)
    assert prep.eligible
    dash = predict_all(models, prep.features)
    for n in MODEL_ORDER:
        direct = predict(models["bundles"][n], prep.features).iloc[0]
        assert dash[n]["p_inactive"] == pytest.approx(float(direct["p_inactive"]), abs=1e-12)
        assert dash[n]["flag"] == bool(direct["flag_inactive"]) and dash[n]["threshold"] == models["bundles"][n]["threshold"]
        assert 0 <= dash[n]["p_inactive"] <= 1


@needs_models
def test_a_fading_student_scores_higher_risk_than_a_steady_one():
    models = load_models()
    p = {k: predict_all(models, prepare(synthetic_student(k, 11), FROZEN).features)["hist_gb"]["p_inactive"] for k in ("steady", "fading")}
    assert p["fading"] > p["steady"]


# ------------------------------------------------------------------------------------------------ parity with the batch pipeline (real data)
@needs_models
@pytest.mark.skipif(not (os.environ.get("EDNET_ZIP") and HAVE_FEATURES), reason="needs EDNET_ZIP and the local feature table")
def test_real_students_from_the_zip_reproduce_the_batch_features_and_predictions():
    """End to end: raw EdNet CSV bytes -> dashboard upload path -> 68 features == stored training features -> same prediction.
    Train-split users only (no validation/test row is used)."""
    from ednet_risk.modeling.data import load_primary
    X, _ = load_primary(("train",), data_dir() / "features_nopay")
    users = X.sample(30, random_state=5).index.tolist()
    models = load_models()
    with zipfile.ZipFile(os.environ["EDNET_ZIP"]) as zf:
        names = {int(re.search(r"u(\d+)\.csv$", i.filename).group(1)): i.filename for i in zf.infolist() if i.filename.endswith(".csv")}
        for u in users:
            raw = zf.read(names[u])
            up = read_upload(raw)
            assert up.df is not None, (u, up.errors)
            prep = prepare(up.df, FROZEN)
            assert prep.eligible, (u, prep.reasons)
            expect = X.loc[[u], FROZEN["feature_names"]]
            np.testing.assert_allclose(prep.features.to_numpy(float), expect.to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=f"user {u}")
            dash = predict_all(models, prep.features)
            for n in MODEL_ORDER:
                direct = predict(models["bundles"][n], expect).iloc[0]["p_inactive"]
                assert dash[n]["p_inactive"] == pytest.approx(float(direct), abs=1e-9)


# ------------------------------------------------------------------------------------------------ charts
def test_bin_labels_that_look_numeric_stay_on_a_categorical_axis():
    """Regression: bins '1','2','3','4-5',... were auto-typed as numbers and the text bins vanished from the live chart."""
    from ednet_risk.app_support import charts
    labels = ["1", "2", "3", "4-5", "6-10", "11-30", "31+"]
    fig = charts.bars(labels, [7, 6, 5, 4, 3, 2, 1])
    assert fig.layout.xaxis.type == "category" and list(fig.data[0].x) == labels
    rows = [{"bin": b, "users": 10, "inactive_rate": 0.5} for b in ["2", "3", "4", "5", "6-7"]]
    assert charts.rate_bars(rows, "x").layout.xaxis.type == "category"
    g = charts.grouped(["1", "2"], {"a": [0.1, 0.2]}, {"a": "#2a78d6"}, "y")
    assert g.layout.xaxis.type == "category"


# ------------------------------------------------------------------------------------------------ page functionality
PAGES = ["overview", "engagement", "models", "fairness", "predict"]


def run_page(name, **kw):
    return AppTest.from_file(str(APP / "views" / f"{name}.py"), default_timeout=180).run(**kw)


def page_text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_without_errors(page):
    at = run_page(page)
    assert not at.exception, [e.value for e in at.exception]
    # Predict needs the git-ignored models; without them it shows a short "unavailable" notice instead of the full page.
    assert not at.error and len(at.markdown) > (5 if HAVE_MODELS or page != "predict" else 1)


def test_router_entrypoint_runs():
    at = AppTest.from_file(str(APP / "Home.py"), default_timeout=180).run()
    assert not at.exception and "Early Student Disengagement Risk Prediction" in page_text(at)


def test_model_page_labels_test_and_validation_and_marks_the_primary():
    at = run_page("models")
    t = page_text(at)
    first_row = str(at.dataframe[0].value["Model"].iloc[0])
    assert "REAL · HELD-OUT TEST" in t and first_row.startswith("★") and "HistGradientBoosting" in first_row
    at.segmented_control[0].set_value("Validation (used to pick settings)").run()
    assert not at.exception and "REAL · VALIDATION" in page_text(at) and at.segmented_control[0].value == "Validation (used to pick settings)"


def test_overview_numbers_on_the_page_are_the_report_numbers():
    t = page_text(run_page("overview"))
    for s in ("297,915", "131,441,538", "47,139", "45.5%"):
        assert s in t


def test_fairness_page_never_claims_fairness_is_proven():
    t = page_text(run_page("fairness"))
    assert "does not prove" in t and "not confirmed academic dropout" in t
    assert "is fair" not in t.replace("does not prove the model is fair", "")


@needs_models
def test_predict_page_shows_nothing_until_input_then_real_model_output():
    at = run_page("predict")
    assert not at.exception and "Primary model · P(inactive" not in page_text(at)        # no pre-filled results
    at.session_state["demo"] = ("steady", 11)
    at.run()
    assert not at.exception
    t = page_text(at)
    assert "SYNTHETIC DEMO" in t and "Primary model · P(inactive" in t
    shown = int(re.search(r'Primary model · P\(inactive for 30 days\)</div><div class="v">(\d+)%', t).group(1))
    models = load_models()
    direct = predict_all(models, prepare(synthetic_student("steady", 11), FROZEN).features)["hist_gb"]["p_inactive"]
    assert shown == round(100 * direct)


def test_missing_models_degrade_gracefully(monkeypatch):
    import ednet_risk.app_support.loaders as loaders
    def boom():
        raise ModelsUnavailable("models/final/ is missing.")
    monkeypatch.setattr(loaders, "frozen_models", boom)
    at = run_page("predict")
    assert not at.exception and "not available on this machine" in page_text(at)


def test_missing_report_stops_the_page_with_a_message(monkeypatch, tmp_path):
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setattr(reports, "REPORTS", tmp_path)
    at = run_page("overview")
    st.cache_data.clear()
    assert not at.exception and at.error and "missing" in str(at.error[0].value).lower()
