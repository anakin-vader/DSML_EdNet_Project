"""Release-hardening regressions: upload edge cases, loader/manifest verification, feature-path invariances and the verifier.

The loader and verifier tests use tiny FIXTURE models trained on random numbers. They test the checking logic (hashes, thresholds,
feature order, failure handling) and are not evidence about the real frozen models; `.\\tasks.ps1 verify` does that on the machine
that has models/final/.
"""
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from ednet_risk.app_support import inference
from ednet_risk.app_support.inference import (MODEL_ORDER, ModelsUnavailable, load_models, predict_all, prepare, read_upload, synthetic_student)
from ednet_risk.config import PROJECT_ROOT, data_dir
from ednet_risk.data.events import compact_events
from ednet_risk.data.schema import ACTIONS, COLUMNS, ITEM_PREFIXES, MS_PER_DAY, PLATFORMS, SOURCES
from ednet_risk.features.behavior import PAYMENT_ACTIONS, window_table
from ednet_risk.features.cohort import dedup_events
from ednet_risk.modeling.predict import save_bundle
from ednet_risk.pipeline import verify_release as vr
from ednet_risk.pipeline.phase4_train import sha256

FROZEN = json.loads((PROJECT_ROOT / "reports" / "phase4_validation" / "frozen_final.json").read_text(encoding="utf-8"))
NAMES = FROZEN["feature_names"]
T0 = 1_565_000_000_000


def csv_bytes(rows, header=COLUMNS) -> bytes:
    return pd.DataFrame(rows, columns=header).to_csv(index=False).encode()


# ------------------------------------------------------------------------------------------------ fixture models (NOT the real ones)
def make_root(tmp_path, tamper=None):
    """A project-like root with three tiny random-data fixture bundles, a matching freeze and a manifest."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, len(NAMES))), rng.integers(0, 2, 300)
    frozen = json.loads(json.dumps(FROZEN))
    (tmp_path / "models" / "final").mkdir(parents=True)
    (tmp_path / "reports" / "phase4_validation").mkdir(parents=True)
    bundles = {}
    for i, n in enumerate(MODEL_ORDER):
        rel = f"models/final/{n}_fixture.joblib"
        thr = 0.40 + 0.01 * i
        save_bundle(tmp_path / rel, Pipeline([("clf", LogisticRegression(max_iter=200))]).fit(X, y), NAMES, thr, {"fixture": True})
        frozen["models"][n].update(sha256=sha256(tmp_path / rel), threshold=thr)
        bundles[n] = rel
    (tmp_path / "models" / "final" / "manifest.json").write_text(json.dumps({"bundles": bundles}), encoding="utf-8")
    if tamper:
        tamper(tmp_path, frozen, bundles)
    (tmp_path / "reports" / "phase4_validation" / "frozen_final.json").write_text(json.dumps(frozen), encoding="utf-8")
    return tmp_path


def test_fixture_models_load_and_score(tmp_path):
    m = load_models(make_root(tmp_path))
    prep = prepare(synthetic_student("steady", 11), FROZEN)
    out = predict_all(m, prep.features)
    assert set(out) == set(MODEL_ORDER) and all(0 <= v["p_inactive"] <= 1 for v in out.values())


def _wrong_threshold(root, frozen, bundles):
    frozen["models"]["hist_gb"]["threshold"] += 0.05


def _wrong_hash(root, frozen, bundles):
    frozen["models"]["logreg"]["sha256"] = "0" * 64


def _reordered_features(root, frozen, bundles):
    b = joblib.load(root / bundles["random_forest"])
    b["feature_names"] = b["feature_names"][::-1]
    joblib.dump(b, root / bundles["random_forest"])
    frozen["models"]["random_forest"]["sha256"] = sha256(root / bundles["random_forest"])


def _garbage_with_matching_hash(root, frozen, bundles):
    (root / bundles["hist_gb"]).write_bytes(b"not a pickle")
    frozen["models"]["hist_gb"]["sha256"] = sha256(root / bundles["hist_gb"])


def _other_sklearn(root, frozen, bundles):
    b = joblib.load(root / bundles["logreg"])
    b["sklearn_version"] = "0.0.1"
    joblib.dump(b, root / bundles["logreg"])
    frozen["models"]["logreg"]["sha256"] = sha256(root / bundles["logreg"])


def _missing_bundle_file(root, frozen, bundles):
    (root / bundles["random_forest"]).unlink()


def _manifest_without_model(root, frozen, bundles):
    del bundles["logreg"]
    (root / "models" / "final" / "manifest.json").write_text(json.dumps({"bundles": bundles}), encoding="utf-8")


def _manifest_not_json(root, frozen, bundles):
    (root / "models" / "final" / "manifest.json").write_text("{oops", encoding="utf-8")


@pytest.mark.parametrize("tamper,needle", [
    (_wrong_threshold, "threshold"), (_wrong_hash, "frozen hash"), (_reordered_features, "feature list or order"),
    (_garbage_with_matching_hash, "could not be loaded"), (_other_sklearn, "scikit-learn"), (_missing_bundle_file, "missing"),
    (_manifest_without_model, "incomplete"), (_manifest_not_json, "unreadable"),
])
def test_loader_refuses_anything_that_differs_from_the_freeze_with_a_clear_message(tmp_path, tamper, needle):
    root = make_root(tmp_path, tamper)
    with pytest.raises(ModelsUnavailable, match=needle):
        load_models(root)


def test_invalid_probability_is_never_shown(tmp_path, monkeypatch):
    m = load_models(make_root(tmp_path))
    prep = prepare(synthetic_student("steady", 11), FROZEN)
    monkeypatch.setattr(inference, "predict", lambda b, X: pd.DataFrame({"p_inactive": [np.nan], "flag_inactive": [False]}))
    with pytest.raises(ValueError, match="invalid probability"):
        predict_all(m, prep.features)


# ------------------------------------------------------------------------------------------------ verifier logic (fixture models)
def test_verifier_passes_on_consistent_fixtures_and_fails_on_tampering(tmp_path):
    ok_models, ok = vr.check_models(make_root(tmp_path / "ok"))
    assert ok[0].status == vr.PASS and ok_models is not None
    inf = vr.check_inference(ok_models, tmp_path / "ok")
    assert inf[0].status == vr.PASS                                   # sanity row may be PASS/WARN for random fixture models
    bad_models, bad = vr.check_models(make_root(tmp_path / "bad", _wrong_hash))
    assert bad_models is None and bad[0].status == vr.FAIL
    none_models, missing = vr.check_models(tmp_path / "nothing")
    assert none_models is None and missing[0].status == vr.BLOCKED


def test_verdict_rules():
    C = vr.Check
    assert vr.verdict([C("a", vr.PASS, ""), C("b", vr.SKIP, ""), C("c", vr.WARN, "")]) == "PASS"
    assert vr.verdict([C("a", vr.PASS, ""), C("b", vr.BLOCKED, "")]) == "INCOMPLETE"
    assert vr.verdict([C("a", vr.BLOCKED, ""), C("b", vr.FAIL, "")]) == "FAIL"


def test_verifier_checks_that_need_no_models_pass_on_the_committed_freeze():
    for chk in (vr.check_freeze_file(PROJECT_ROOT), vr.check_reports(PROJECT_ROOT), vr.check_feature_path(PROJECT_ROOT)):
        assert chk.status == vr.PASS, (chk.name, chk.detail)


def test_freeze_hash_check_tolerates_a_crlf_checkout(tmp_path):
    root = tmp_path
    (root / "reports" / "phase4_validation").mkdir(parents=True)
    (root / "reports" / "phase5_test").mkdir(parents=True)
    src = (PROJECT_ROOT / vr.FROZEN_REL).read_bytes().replace(b"\r\n", b"\n")
    (root / vr.FROZEN_REL).write_bytes(src.replace(b"\n", b"\r\n"))
    import hashlib
    (root / "reports" / "phase5_test" / "TEST_EVALUATED.json").write_text(json.dumps({"frozen_file_sha256": hashlib.sha256(src).hexdigest()}), encoding="utf-8")
    assert vr.check_freeze_file(root).status == vr.PASS
    (root / vr.FROZEN_REL).write_bytes(src.replace(b"0.35", b"0.36", 1))
    assert vr.check_freeze_file(root).status == vr.FAIL


# ------------------------------------------------------------------------------------------------ upload edge cases
def good_rows(days=(0, 1, 2), per_day=4):
    return [[T0 + d * MS_PER_DAY + i * 20_000, a, f"q{100 + i}", None, "sprint", None, "mobile"]
            for d in days for i, a in enumerate(["enter", "respond", "submit", "quit"][:per_day])]


def test_utf8_bom_from_a_spreadsheet_export_is_accepted():
    up = read_upload(b"\xef\xbb\xbf" + csv_bytes(good_rows()))
    assert up.df is not None and not up.errors


@pytest.mark.parametrize("data", [b"\x00\x01\x02\xff\xfe" * 50, b"timestamp,action_type\n", b"\n\n\n", b"a,b\n1,2,3,4,5\n"])
def test_garbage_files_are_rejected_without_an_exception(data):
    up = read_upload(data)
    assert up.df is None and up.errors


def test_extra_and_duplicate_columns_are_rejected():
    extra = pd.DataFrame(good_rows(), columns=COLUMNS).assign(extra=1).to_csv(index=False).encode()
    assert "Unexpected: extra" in read_upload(extra).errors[0]
    swapped = pd.DataFrame(good_rows(), columns=COLUMNS)[COLUMNS[::-1]].to_csv(index=False).encode()
    assert read_upload(swapped).df is None


def test_non_finite_and_float_timestamps():
    inf = read_upload(csv_bytes([["inf", "enter", "q1", None, "sprint", None, "mobile"]]))
    assert inf.df is None and inf.errors
    ok = read_upload(csv_bytes([[f"{T0}.0", "enter", "q1", None, "sprint", None, "mobile"]] + good_rows()))
    assert ok.df is not None


def test_eligibility_rules_match_the_training_cohort_without_models():
    """prepare() needs only the tracked freeze, so the rules are testable on every machine."""
    ok = prepare(read_upload(csv_bytes(good_rows(days=(0, 1, 2)))).df, FROZEN)
    assert ok.eligible and ok.features.shape == (1, 68) and list(ok.features.columns) == NAMES
    exactly5 = prepare(read_upload(csv_bytes(good_rows(days=(0,), per_day=4) + good_rows(days=(1,), per_day=1))).df, FROZEN)
    assert exactly5.eligible                                       # 5 events, 2 days: the boundary is inclusive
    four = prepare(read_upload(csv_bytes(good_rows(days=(0,), per_day=3) + good_rows(days=(1,), per_day=1))).df, FROZEN)
    assert not four.eligible and four.features is not None and any("event" in r for r in four.reasons)
    one_day = prepare(read_upload(csv_bytes(good_rows(days=(0,), per_day=4) * 2)).df, FROZEN)
    assert not one_day.eligible and any("active day" in r for r in one_day.reasons)
    unconfirmed = prepare(read_upload(csv_bytes(good_rows())).df, FROZEN, window_complete=False)
    assert not unconfirmed.eligible and any("confirm" in r for r in unconfirmed.reasons)


def test_window_boundary_is_inclusive_at_exactly_k_days_like_training():
    rows = good_rows(days=(0, 1), per_day=3) + [[T0 + 7 * MS_PER_DAY, "enter", "q9", None, "sprint", None, "mobile"],
                                                [T0 + 7 * MS_PER_DAY + 1, "enter", "q9", None, "sprint", None, "mobile"]]
    prep = prepare(read_upload(csv_bytes(rows)).df, FROZEN)
    assert prep.indicators["events_in_window"] == 7 and prep.indicators["events_after_anchor_ignored"] == 1


def test_duplicate_and_out_of_order_rows_do_not_change_features():
    df = synthetic_student("steady", 5)
    base = prepare(df, FROZEN).features
    messy = pd.concat([df, df.iloc[:7]]).sample(frac=1.0, random_state=3)
    up = read_upload(messy.to_csv(index=False).encode())
    assert any("not in time order" in w for w in up.warnings)
    pd.testing.assert_frame_equal(prepare(up.df, FROZEN).features, base)


def test_non_finite_features_block_the_prediction_instead_of_reaching_the_model(monkeypatch):
    real = inference.window_table

    def nan_table(*a, **k):
        f, labels = real(*a, **k)
        f["recency_days"] = np.nan
        return f, labels
    monkeypatch.setattr(inference, "window_table", nan_table)
    prep = prepare(synthetic_student("steady", 11), FROZEN)
    assert not prep.eligible and prep.features is None and any("recency_days" in r for r in prep.reasons)


def test_a_missing_frozen_feature_is_an_error_not_a_placeholder():
    changed = dict(FROZEN, feature_names=NAMES + ["a_feature_the_code_does_not_make"])
    with pytest.raises(ValueError, match="no longer produces"):
        prepare(synthetic_student("steady", 11), changed)


# ------------------------------------------------------------------------------------------------ CSV path == batch path on REAL sample events
SAMPLE = data_dir() / "sample_n3000_seed42" / "chunk_0000.events.parquet"


@pytest.mark.skipif(not SAMPLE.exists(), reason="needs the local 3k-user sample cache (git-ignored)")
def test_csv_upload_path_reproduces_the_batch_feature_table_on_real_sample_students():
    """Real EdNet events from the local sample cache -> back to raw KT4 strings -> upload path -> prepare(); compared with
    window_table() applied directly to the cache, exactly as the training pipeline does. No models involved."""
    ev = pd.read_parquet(SAMPLE)
    codes = tuple(ACTIONS.index(a) + 1 for a in PAYMENT_ACTIONS)
    batch_ev, _ = dedup_events(ev)
    feats, labels = window_table(batch_ev, 7, 30, 5, 30.0, codes)
    ok = labels[labels["active_days_window"] >= 2]["user_id"].to_numpy()
    assert len(ok) > 100
    feats = feats.set_index("user_id")
    for uid in ok[:60]:
        u = ev[ev["user_id"] == uid]
        raw = pd.DataFrame({
            "timestamp": u["ts"].astype(str),
            "action_type": [ACTIONS[c - 1] for c in u["action"]],
            "item_id": [None if p == 0 else f"{ITEM_PREFIXES[p - 1]}{n}" for p, n in zip(u["item_prefix"], u["item_num"])],
            "cursor_time": None,
            "source": [None if c <= 0 else SOURCES[c - 1] for c in u["source"]],
            "user_answer": None,
            "platform": [None if c <= 0 else PLATFORMS[c - 1] for c in u["platform"]]})[COLUMNS]
        up = read_upload(raw.to_csv(index=False).encode())
        assert up.df is not None, (uid, up.errors)
        prep = prepare(up.df, FROZEN)
        assert prep.eligible, (uid, prep.reasons)
        np.testing.assert_allclose(prep.features.to_numpy(float), feats.loc[[uid], NAMES].to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=f"user {uid}")


# ------------------------------------------------------------------------------------------------ the Predict page with fixture models
def run_predict(monkeypatch, models=None, predict_boom=False):
    import ednet_risk.app_support.loaders as loaders
    if models is not None:
        monkeypatch.setattr(loaders, "frozen_models", lambda: models)
    if predict_boom:
        monkeypatch.setattr(inference, "predict_all", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "views" / "predict.py"), default_timeout=180)
    at.session_state["demo"] = ("steady", 11)
    return at.run()


def page_text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown) + " ".join(str(e.value) for e in at.error)


def test_predict_page_with_fixture_models_shows_the_models_own_numbers(tmp_path, monkeypatch):
    models = load_models(make_root(tmp_path))
    at = run_predict(monkeypatch, models)
    t = page_text(at)
    assert not at.exception and "SYNTHETIC DEMO" in t and "REAL FROZEN MODELS" in t
    direct = predict_all(models, prepare(synthetic_student("steady", 11), FROZEN).features)["hist_gb"]["p_inactive"]
    assert f'{round(100 * direct)}%' in t


def test_predict_page_reports_a_scoring_failure_instead_of_crashing(tmp_path, monkeypatch):
    at = run_predict(monkeypatch, load_models(make_root(tmp_path)), predict_boom=True)
    assert not at.exception and any("No prediction could be made" in str(e.value) for e in at.error)
    assert "Primary model" not in page_text(at)


def test_predict_page_without_models_does_not_claim_real_models_or_show_scores(monkeypatch):
    import ednet_risk.app_support.loaders as loaders

    def boom():
        raise ModelsUnavailable("models/final/ is missing.")
    monkeypatch.setattr(loaders, "frozen_models", boom)
    t = page_text(run_predict(monkeypatch))
    assert "MODEL FILES NOT LOADED" in t and "REAL FROZEN MODELS" not in t and "P(inactive" not in t
