import json

import numpy as np
import pytest

from ednet_risk.config import PROJECT_ROOT
from ednet_risk.modeling.models import MODEL_NAMES
from ednet_risk.pipeline.phase4_train import sha256
from ednet_risk.pipeline.phase5_freeze import DIRECT, PRIMARY, id_fingerprint
from ednet_risk.pipeline.phase5_test_eval import FROZEN

pytestmark = pytest.mark.skipif(not FROZEN.exists(), reason="freeze not written yet")


def frozen():
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def test_freeze_records_the_approved_decision():
    f = frozen()
    assert f["primary_model"] == PRIMARY == "hist_gb"
    assert f["n_features"] == 68 == len(f["feature_names"]) == len(set(f["feature_names"]))
    assert not set(DIRECT) & set(f["feature_names"])
    assert set(f["models"]) == set(MODEL_NAMES) == set(f["reference_models_72_features"])
    assert f["splits"]["sizes"] == {"train": 32997, "val": 7071, "test": 7071}
    c = f["cohort"]
    assert (c["K_days"], c["H_days"], c["min_events"], c["min_active_days"]) == (7, 30, 5, 2)
    assert "NOT confirmed dropout" in c["target"] and "working_assumption" in c["shared_clock"]
    assert all(0 < m["threshold"] < 1 for m in f["models"].values())


@pytest.mark.skipif(not (PROJECT_ROOT / "models" / "final").exists(), reason="model artifacts are local (git-ignored)")
def test_final_bundles_match_the_freeze_and_load_for_inference():
    from ednet_risk.modeling.predict import load_bundle, predict
    f = frozen()
    for n in MODEL_NAMES:
        path = PROJECT_ROOT / f["models"][n]["bundle"]
        assert sha256(path) == f["models"][n]["sha256"]
        b = load_bundle(path)
        assert b["feature_names"] == f["feature_names"] and abs(b["threshold"] - f["models"][n]["threshold"]) < 1e-12
    import pandas as pd
    X = pd.DataFrame(np.zeros((2, 68)), columns=f["feature_names"])
    X["recency_days"] = [0.2, 6.5]
    p = predict(load_bundle(PROJECT_ROOT / f["models"][PRIMARY]["bundle"]), X)
    assert p["p_inactive"].between(0, 1).all() and p["p_inactive"].iloc[1] > p["p_inactive"].iloc[0]   # stale user scores higher


def test_split_fingerprint_is_order_invariant_and_sensitive():
    ids = np.array([5, 9, 2, 100])
    assert id_fingerprint(ids) == id_fingerprint(ids[::-1])
    assert id_fingerprint(ids) != id_fingerprint(np.array([5, 9, 2, 101]))
