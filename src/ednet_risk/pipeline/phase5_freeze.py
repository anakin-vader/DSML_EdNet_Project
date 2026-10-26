"""Phase 5a: write reports/phase4_validation/frozen_final.json BEFORE the held-out test split is evaluated.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase5_freeze

Uses train/validation information only (model files were fit on train; thresholds come from validation). Reads only the
user_id and split columns of the cohort table for split fingerprints. Also copies the final bundles to models/final/ (git-ignored)
for the dashboard; the originals are left in place. Commit the written file before running phase5_test_eval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from ..config import PROJECT_ROOT, data_dir, load_config
from ..modeling.data import load_primary
from ..modeling.evaluate import best_f1_threshold, ranking_metrics
from ..modeling.models import MODEL_NAMES
from ..modeling.predict import load_bundle, predict
from .phase4_train import sha256

VARIANT = "B_payment_events_removed"
PRIMARY = "hist_gb"
DIRECT = ["n_pay", "n_refund", "n_enroll_coupon", "n_payment_events"]


def id_fingerprint(ids) -> str:
    return hashlib.sha256(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()


def describe_pipeline(pipe) -> dict:
    clf = pipe.steps[-1][1]
    keep = ("C", "max_iter", "n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "max_leaf_nodes",
            "l2_regularization", "early_stopping", "validation_fraction", "n_iter_no_change", "random_state")
    out = {"steps": [n for n, _ in pipe.steps], "estimator": type(clf).__name__,
           "hyperparameters": {k: v for k, v in clf.get_params().items() if k in keep}}
    if "log" in pipe.named_steps:
        out["log1p_skew_threshold"] = pipe.named_steps["log"].threshold
        out["log1p_columns_learned_on_train"] = int(len(pipe.named_steps["log"].columns_))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=data_dir() / "features")
    ap.add_argument("--features-nopay", type=Path, default=data_dir() / "features_nopay")
    ap.add_argument("--models", type=Path, default=PROJECT_ROOT / "models" / "ablation_nopay")
    ap.add_argument("--models-ref", type=Path, default=PROJECT_ROOT / "models" / "primary_v1")
    ap.add_argument("--models-final", type=Path, default=PROJECT_ROOT / "models" / "final")
    args = ap.parse_args(argv)
    cfg = load_config()
    t, rep = cfg["target"], PROJECT_ROOT / "reports"
    out_path = rep / "phase4_validation" / "frozen_final.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; the freeze is written once")

    old = json.loads((rep / "phase4_validation" / "frozen.json").read_text(encoding="utf-8"))
    abl = json.loads((rep / "phase4a_payment_ablation" / "metrics.json").read_text(encoding="utf-8"))
    nopay_summary = json.loads((rep / "phase4a_payment_ablation" / "features_summary" / "summary.json").read_text(encoding="utf-8"))

    XvB, yv = load_primary(("val",), args.features_nopay)       # validation rows only
    Xv, _ = load_primary(("val",), args.features)
    y = yv.to_numpy()

    models, ref_models = {}, {}
    args.models_final.mkdir(parents=True, exist_ok=True)
    for n in MODEL_NAMES:
        src = args.models / f"{n}__{VARIANT}.joblib"
        b = load_bundle(src)
        assert b["meta"]["ablation"] == VARIANT and b["sklearn_version"] == sklearn.__version__
        assert not set(DIRECT) & set(b["feature_names"]) and len(b["feature_names"]) == 68
        s = predict(b, XvB)["p_inactive"].to_numpy()
        thr = best_f1_threshold(y, s)
        assert abs(thr - b["threshold"]) < 1e-9, f"{n}: validation max-F1 threshold does not reproduce"
        assert abs(thr - abl["results_validation"][f"{n}__{VARIANT}"]["threshold"]) < 1e-9
        dst = args.models_final / f"{n}_nopay.joblib"
        shutil.copy2(src, dst)
        assert sha256(dst) == sha256(src)
        models[n] = {"bundle": f"models/final/{n}_nopay.joblib", "source": f"models/ablation_nopay/{n}__{VARIANT}.joblib",
                     "sha256": sha256(dst), "threshold": float(b["threshold"]), "threshold_rule": "max F1 on validation split",
                     "pipeline": describe_pipeline(b["pipeline"]), "validation": ranking_metrics(y, s),
                     "selected_hyperparameters_from": "reports/phase4_validation/frozen.json (original validation grid; not re-tuned)",
                     "trained_on": b["meta"].get("note", "")}
        feature_names = b["feature_names"]
    for n in MODEL_NAMES:
        b = load_bundle(args.models_ref / f"{n}.joblib")
        assert sha256(args.models_ref / f"{n}.joblib") == old["models"][n]["model_sha256"]
        ref_models[n] = {"bundle": f"models/primary_v1/{n}.joblib", "sha256": old["models"][n]["model_sha256"],
                         "threshold": old["models"][n]["threshold"], "n_features": len(b["feature_names"]),
                         "role": "pre-specified REFERENCE comparison (includes payment information); never replaces the primary model"}
    assert all(m["bundle"] for m in models.values())

    lowact = best_f1_threshold(y, -XvB["n_last24h"].to_numpy(float))
    coh = pd.read_parquet(args.features / "cohort.parquet", columns=["user_id", "in_primary", "split"])
    coh = coh[coh["in_primary"]]
    frozen = {
        "note": "Frozen from training/validation information only, BEFORE the held-out test split was evaluated. "
                "The test evaluation must not change any value here (feature set, cohort, splits, models, thresholds).",
        "primary_model": PRIMARY, "primary_variant": "Variant B: payment events removed from every feature (68 features)",
        "decision": "approved by the project owner after the validation-only payment ablation (reports/phase4a_payment_ablation)",
        "cohort": {"name": "primary", "K_days": t["observation_days"], "H_days": t["horizon_days"], "min_events": t["min_events"],
                   "min_active_days": t["min_active_days"], "censor_margin_days": t["censor_margin_days"],
                   "shared_clock": f"{t['shared_clock_status']} ({t['timestamps_shared_clock']}); used only for the censoring guard",
                   "target": "future inactivity: no event in (anchor, anchor+H]; NOT confirmed dropout"},
        "splits": {"fractions": cfg["split"], "level": "user (one row per user), stratified, seed from config",
                   "sizes": {s: int((coh["split"] == s).sum()) for s in ("train", "val", "test")},
                   "user_id_sha256": {s: id_fingerprint(coh.loc[coh["split"] == s, "user_id"]) for s in ("train", "val", "test")}},
        "feature_table": {"dir": "data/features_nopay", "content_hash": nopay_summary["features_content_hash"],
                          "excluded_actions_from_features": nopay_summary["config"]["excluded_actions_from_features"]},
        "feature_names": list(feature_names), "n_features": len(feature_names),
        "protocol": {
            "evaluation": "single pass over the primary test split (n=7,071) via phase5_test_eval; no --force; a lock file blocks reruns",
            "metrics": ["PR-AUC (primary)", "ROC-AUC", "precision", "recall", "F1", "accuracy", "balanced accuracy", "confusion matrix",
                        "Brier", "ECE + reliability bins"],
            "bootstrap": {"resamples": 2000, "seed": cfg["split"]["seed"], "pairs": "each payment-free model vs recency baseline; "
                          "HistGB vs RF and vs LR; primary vs its 72-feature reference"},
            "reference_models": "original 72-feature models are reported separately and cannot replace the primary model",
            "after_test": "no change to features, cohort, splits, models or thresholds"},
        "models": models,
        "baselines": {"recency_learning_events_only": {"threshold": abl["results_validation"]["recency_B"]["threshold"], "score": "recency_days of the payment-free table"},
                      "low_recent_activity": {"threshold": lowact, "score": "-n_last24h of the payment-free table"},
                      "recency_original_reference": {"threshold": old["baselines"]["recency"]["threshold"], "score": "recency_days of the 72-feature table"},
                      "always_predict_inactive": {}, "majority_class_predict_active": {}},
        "reference_models_72_features": ref_models,
        "environment": {"sklearn": sklearn.__version__, "seed": cfg["split"]["seed"]},
    }
    out_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    manifest = {"primary": PRIMARY, "bundles": {n: models[n]["bundle"] for n in MODEL_NAMES}, "sha256": {n: models[n]["sha256"] for n in MODEL_NAMES},
                "frozen_file": "reports/phase4_validation/frozen_final.json", "load_with": "ednet_risk.modeling.predict.load_bundle / predict"}
    (args.models_final / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"written": str(out_path), "primary": PRIMARY, "thresholds": {n: models[n]["threshold"] for n in MODEL_NAMES},
                      "split_sizes": frozen["splits"]["sizes"], "n_features": len(feature_names)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
