import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from ednet_risk.config import load_config
from ednet_risk.modeling.data import FORBIDDEN_FEATURES, load_primary
from ednet_risk.modeling.evaluate import (best_f1_threshold, calibration, paired_bootstrap, ranking_metrics,
                                          threshold_metrics)
from ednet_risk.modeling.models import MODEL_NAMES, LogSkewed, expand_grid, make_pipeline
from ednet_risk.modeling.predict import load_bundle, predict, save_bundle

SMALL = {"logreg": {"C": 1.0}, "random_forest": {"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 5},
         "hist_gb": {"learning_rate": 0.1, "max_leaf_nodes": 7, "l2_regularization": 0.0, "max_iter": 30, "n_iter_no_change": 5}}


def synth(n=600, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.exponential(5, n), "b": rng.normal(size=n), "c": rng.integers(0, 5, n).astype(float)})
    y = (rng.random(n) < 1 / (1 + np.exp(-(X["b"] * 1.5 if signal else 0)))).astype(int)
    return X, y


def test_test_split_is_unreachable_without_flag(tmp_path):
    with pytest.raises(PermissionError):
        load_primary(("train", "test"), tmp_path)


def _write_tables(d, n=60):
    rng = np.random.default_rng(1)
    split = np.array(["train", "val", "test"])[np.arange(n) % 3]
    pd.DataFrame({"user_id": np.arange(n), "label": rng.integers(0, 2, n), "in_primary": np.arange(n) % 5 != 0, "split": split}).to_parquet(d / "cohort.parquet")
    pd.DataFrame({"user_id": np.arange(n), "x1": rng.random(n), "x2": rng.random(n)}).to_parquet(d / "features.parquet")


def test_loader_returns_only_requested_primary_rows(tmp_path):
    _write_tables(tmp_path)
    X, y = load_primary(("train",), tmp_path)
    coh = pd.read_parquet(tmp_path / "cohort.parquet")
    expect = coh[coh.in_primary & (coh.split == "train")].user_id
    assert set(X.index) == set(expect) and list(X.columns) == ["x1", "x2"] and (X.index == y.index).all()
    Xt, _ = load_primary(("test",), tmp_path, allow_test=True)
    assert not set(Xt.index) & set(X.index)


def test_loader_rejects_label_input_columns(tmp_path):
    _write_tables(tmp_path)
    f = pd.read_parquet(tmp_path / "features.parquet")
    f["n_future"] = 0
    f.to_parquet(tmp_path / "features.parquet")
    with pytest.raises(AssertionError):
        load_primary(("train",), tmp_path)
    assert {"label", "n_future", "n_after", "split"} <= FORBIDDEN_FEATURES


def test_logskewed_learns_only_from_fit_data():
    A, _ = synth(seed=0)
    t = LogSkewed(2.0).fit(A.to_numpy())
    assert list(t.columns_) == [0]                       # exponential column 'a' is skewed; normal/small-int are not
    B = A.copy()
    B["b"] = B["b"] ** 3 + 50                            # a very different "validation" set must not change what was learned
    before = t.columns_.copy()
    out = t.transform(B.to_numpy())
    assert (t.columns_ == before).all() and np.allclose(out[:, 1], B["b"])


def test_best_f1_threshold_matches_brute_force():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = np.round(y * 0.8 + rng.normal(size=300), 1)      # rounded -> many ties
    thr = best_f1_threshold(y, s)
    brute = max(f1_score(y, s >= c) for c in np.unique(s))
    assert f1_score(y, s >= thr) == pytest.approx(brute)
    m = threshold_metrics(y, s, thr)
    c = m["confusion"]
    assert c["tp"] + c["fp"] + c["tn"] + c["fn"] == 300 and m["f1"] == pytest.approx(brute)


def test_constant_scores_carry_no_ranking_information():
    y = np.array([0, 1, 1, 0, 1])
    assert ranking_metrics(y, np.ones(5)) == {"roc_auc": 0.5, "pr_auc": pytest.approx(0.6)}
    assert threshold_metrics(y, np.zeros(5), np.inf)["f1"] == 0.0


def test_calibration_of_a_calibrated_score_is_small():
    rng = np.random.default_rng(3)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert calibration(y, p)["ece"] < 0.02


def test_paired_bootstrap_detects_a_real_difference_and_no_difference():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 800)
    good = y + rng.normal(0, 0.7, 800)
    noise = rng.normal(size=800)
    thr = {k: best_f1_threshold(y, v) for k, v in {"ref": noise, "good": good, "same": noise}.items()}
    res = paired_bootstrap(y, {"ref": noise, "good": good, "same": noise}, thr, "ref", 200, 0)["vs_reference"]
    assert res["good"]["roc_auc"]["ci_excludes_zero"] and res["good"]["roc_auc"]["mean_delta"] > 0.2
    assert res["same"]["roc_auc"]["mean_delta"] == 0 and res["same"]["pr_auc"]["mean_delta"] == 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_pipeline_is_deterministic_and_bundle_roundtrips(name, tmp_path):
    X, y = synth()
    Xtr, ytr, Xva = X.iloc[:400], y[:400], X.iloc[400:]
    p1 = make_pipeline(name, SMALL[name], 42).fit(Xtr.to_numpy(), ytr)
    p2 = make_pipeline(name, SMALL[name], 42).fit(Xtr.to_numpy(), ytr)
    s1, s2 = p1.predict_proba(Xva.to_numpy())[:, 1], p2.predict_proba(Xva.to_numpy())[:, 1]
    assert np.abs(s1 - s2).max() < 1e-12                             # same seed -> same model (parallel RF sums in varying order)
    save_bundle(tmp_path / "m.joblib", p1, list(X.columns), 0.5, {"model": name})
    b = load_bundle(tmp_path / "m.joblib")
    out = predict(b, Xva.sample(frac=1, random_state=0, axis=1))     # column order in the input does not matter
    assert np.allclose(out["p_inactive"].to_numpy(), s1)
    assert (out["flag_inactive"] == (out["p_inactive"] >= 0.5)).all()
    with pytest.raises(ValueError):
        predict(b, Xva.drop(columns="b"))


def test_double_permutation_gives_chance_level_and_detects_contamination():
    """Shuffle train AND validation labels independently: a clean pipeline scores ~0.5. (Shuffling only the train labels
    proves nothing: validation labels still depend on the features, so a noise-trained model lands on either side of 0.5.)"""
    X, y = synth(2000, signal=True)
    Xtr, Xva = X.iloc[:1400], X.iloc[1400:]
    rng = np.random.default_rng(0)
    ytr_p, yva_p = rng.permutation(y[:1400]), rng.permutation(y[1400:])
    for name in MODEL_NAMES:
        s = make_pipeline(name, SMALL[name], 42).fit(Xtr.to_numpy(), ytr_p).predict_proba(Xva.to_numpy())[:, 1]
        assert abs(ranking_metrics(yva_p, s)["roc_auc"] - 0.5) < 0.08
    # the detector has power: if validation rows leak into the fit, a flexible model memorises the shuffled labels
    rf = {"n_estimators": 50, "max_depth": None, "min_samples_leaf": 1}
    leaked = make_pipeline("random_forest", rf, 42).fit(Xva.to_numpy(), yva_p).predict_proba(Xva.to_numpy())[:, 1]
    assert ranking_metrics(yva_p, leaked)["roc_auc"] > 0.9
    s = make_pipeline("logreg", SMALL["logreg"], 42).fit(Xtr.to_numpy(), y[:1400]).predict_proba(Xva.to_numpy())[:, 1]
    assert ranking_metrics(y[1400:], s)["roc_auc"] > 0.7             # the same pipeline does learn when there is signal


def test_grid_sizes_match_the_plan():
    cfg = load_config()["training"]
    assert [len(expand_grid(n, cfg[n])) for n in MODEL_NAMES] == [4, 9, 8]
    assert all(g["n_estimators"] == 300 for g in expand_grid("random_forest", cfg["random_forest"]))
