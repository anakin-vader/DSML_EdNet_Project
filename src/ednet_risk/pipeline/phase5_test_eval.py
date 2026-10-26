"""Phase 5b: the ONE-TIME held-out test evaluation of the frozen payment-free models.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase5_test_eval --split val     (dry run on validation; same code path)
    .\\tasks.ps1 run -m ednet_risk.pipeline.phase5_test_eval                 (the single test evaluation)

Protections: there is no --force. The test run (1) requires reports/phase4_validation/frozen_final.json to be committed and
unmodified in git, (2) re-checks every model SHA-256, split fingerprint and feature list against it, (3) refuses to start if
the lock file reports/phase5_test/TEST_EVALUATED.json exists and writes that lock before any test row is loaded. Nothing is
refit or re-thresholded; the frozen thresholds are applied as-is.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, data_dir, load_config
from ..modeling.data import load_primary
from ..modeling.evaluate import calibration, paired_bootstrap, ranking_metrics, threshold_metrics, tradeoff
from ..modeling.models import MODEL_NAMES
from ..modeling.predict import load_bundle, predict
from .phase4_train import sha256
from .phase5_freeze import DIRECT, id_fingerprint

FROZEN = PROJECT_ROOT / "reports" / "phase4_validation" / "frozen_final.json"
EXPECTED_N = {"test": 7071, "val": 7071}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=PROJECT_ROOT).stdout.strip()


def verify_frozen_is_committed() -> str:
    """Fail closed: the frozen file must be tracked and identical to HEAD, so it cannot have been edited after seeing results."""
    rel = FROZEN.relative_to(PROJECT_ROOT).as_posix()
    git("ls-files", "--error-unmatch", rel)
    if git("status", "--porcelain", "--", rel):
        raise SystemExit(f"{rel} has uncommitted changes; the freeze must be committed and untouched")
    return git("log", "-1", "--format=%H", "--", rel)


def describe(y, s, thr: float, prob: bool) -> dict:
    out = {**ranking_metrics(y, s), **threshold_metrics(y, s, thr)}
    if prob:
        c = calibration(y, s)
        out.update(brier=c["brier"], ece=c["ece"], reliability=c["reliability"])
    return out


def group_table(y, s, thr, payer) -> dict:
    out = {}
    for g, m in (("payers", payer), ("non_payers", ~payer)):
        t = threshold_metrics(y[m], s[m], thr)
        out[g] = {"n": int(m.sum()), "inactive_rate": float(y[m].mean()), "flagged_rate": t["predicted_positive_rate"],
                  "precision": t["precision"], "recall": t["recall"], "roc_auc_within_group": ranking_metrics(y[m], s[m])["roc_auc"],
                  "mean_predicted": float(s[m].mean())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--features", type=Path, default=data_dir() / "features")
    ap.add_argument("--features-nopay", type=Path, default=data_dir() / "features_nopay")
    args = ap.parse_args(argv)
    is_test = args.split == "test"
    out_dir = PROJECT_ROOT / "reports" / "phase5_test" if is_test else data_dir() / "_phase5_dryrun_val"
    lock = out_dir / "TEST_EVALUATED.json"
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    commit = verify_frozen_is_committed()

    if is_test:
        if lock.exists():
            raise SystemExit(f"{lock} exists: the held-out test split has already been evaluated. Refusing to run again.")
        out_dir.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({"status": "started", "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                    "frozen_file_sha256": sha256(FROZEN), "frozen_commit": commit}, indent=2), encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- integrity of everything frozen ----
    for n in MODEL_NAMES:
        assert sha256(PROJECT_ROOT / frozen["models"][n]["bundle"]) == frozen["models"][n]["sha256"], f"{n} bundle changed"
        assert sha256(PROJECT_ROOT / frozen["reference_models_72_features"][n]["bundle"]) == frozen["reference_models_72_features"][n]["sha256"]
    names = frozen["feature_names"]
    seed = frozen["environment"]["seed"]

    # ---- load the requested split (the only place test rows are ever loaded) ----
    X, y_s = load_primary((args.split,), args.features_nopay, allow_test=is_test)
    XR, yR = load_primary((args.split,), args.features, allow_test=is_test)
    assert (X.index == XR.index).all() and (y_s == yR).all() and len(X) == EXPECTED_N[args.split]
    assert id_fingerprint(X.index) == frozen["splits"]["user_id_sha256"][args.split], "split membership differs from the freeze"
    dropped = [c for c in X.columns if c not in names]            # the payment-free table keeps the 4 payment columns, all zero
    assert dropped == DIRECT and (X[dropped] == 0).all().all() and set(names) <= set(X.columns), "feature list differs from the freeze"
    X = X[names]
    y = y_s.to_numpy()
    payer = (XR["n_payment_events"] > 0).to_numpy()

    scores, thr, res = {}, {}, {}
    for n in MODEL_NAMES:                                         # frozen payment-free models
        b = load_bundle(PROJECT_ROOT / frozen["models"][n]["bundle"])
        assert abs(b["threshold"] - frozen["models"][n]["threshold"]) < 1e-12
        scores[n], thr[n] = predict(b, X)["p_inactive"].to_numpy(), frozen["models"][n]["threshold"]
        res[n] = describe(y, scores[n], thr[n], True)
    base = frozen["baselines"]
    scores["recency"], thr["recency"] = X["recency_days"].to_numpy(float), base["recency_learning_events_only"]["threshold"]
    scores["low_recent_activity"], thr["low_recent_activity"] = -X["n_last24h"].to_numpy(float), base["low_recent_activity"]["threshold"]
    for k in ("recency", "low_recent_activity"):
        res[k] = describe(y, scores[k], thr[k], False)
    res["always_predict_inactive"] = {**ranking_metrics(y, np.ones(len(y))), **threshold_metrics(y, np.ones(len(y)), -np.inf)}
    res["majority_class_predict_active"] = {**ranking_metrics(y, np.zeros(len(y))), **threshold_metrics(y, np.zeros(len(y)), np.inf)}

    ref = {}                                                      # pre-specified 72-feature reference models
    for n in MODEL_NAMES:
        b = load_bundle(PROJECT_ROOT / frozen["reference_models_72_features"][n]["bundle"])
        ref[n] = predict(b, XR)["p_inactive"].to_numpy()
        assert abs(b["threshold"] - frozen["reference_models_72_features"][n]["threshold"]) < 1e-12
        res[f"{n}__REFERENCE_72_features"] = describe(y, ref[n], b["threshold"], True)
    ref_recency = XR["recency_days"].to_numpy(float)
    res["recency__REFERENCE_original"] = describe(y, ref_recency, base["recency_original_reference"]["threshold"], False)

    # ---- paired bootstrap on the same rows ----
    nb = frozen["protocol"]["bootstrap"]["resamples"]
    boot = {
        "payment_free_models_vs_recency": paired_bootstrap(y, {k: scores[k] for k in ("recency", *MODEL_NAMES)},
                                                           {k: thr[k] for k in ("recency", *MODEL_NAMES)}, "recency", nb, seed),
        "among_payment_free_models_ref_hist_gb": paired_bootstrap(y, {k: scores[k] for k in ("hist_gb", "random_forest", "logreg")},
                                                                 {k: thr[k] for k in ("hist_gb", "random_forest", "logreg")}, "hist_gb", nb, seed)}
    pair = {"hist_gb": scores["hist_gb"], "hist_gb__REFERENCE_72": ref["hist_gb"]}
    pair_thr = {"hist_gb": thr["hist_gb"], "hist_gb__REFERENCE_72": frozen["reference_models_72_features"]["hist_gb"]["threshold"]}
    boot["primary_vs_its_72_feature_reference"] = paired_bootstrap(y, pair, pair_thr, "hist_gb__REFERENCE_72", nb, seed)

    groups = {"share_payers": float(payer.mean()), "primary_hist_gb": group_table(y, scores["hist_gb"], thr["hist_gb"], payer),
              "reference_72_hist_gb": group_table(y, ref["hist_gb"], pair_thr["hist_gb__REFERENCE_72"], payer),
              "recency": group_table(y, scores["recency"], thr["recency"], payer)}
    out = {"split": args.split, "n": int(len(y)), "prevalence": float(y.mean()), "frozen_file_sha256": sha256(FROZEN), "frozen_commit": commit,
           "primary_model": frozen["primary_model"], "results": res, "paired_bootstrap": boot, "payer_groups": groups,
           "primary_tradeoff": tradeoff(y, scores["hist_gb"]),
           "note": ("Frozen configuration evaluated once; no value was changed after seeing these results. " if is_test else
                    "Validation dry run of the evaluation code path (not a test result). ") +
                   "Variant B reduces dependence on payment information; it does not prove fairness."}
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(to_markdown(out), encoding="utf-8")
    if is_test:
        lock.write_text(json.dumps({"status": "complete", "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "n_test": int(len(y)),
                                    "frozen_file_sha256": sha256(FROZEN), "frozen_commit": commit}, indent=2), encoding="utf-8")
    print(to_markdown(out))
    return 0


def to_markdown(o: dict) -> str:
    r = o["results"]
    L = [f"# Phase 5 {'HELD-OUT TEST' if o['split'] == 'test' else 'DRY RUN (validation)'} evaluation: primary cohort, n={o['n']}, prevalence {o['prevalence']:.3f}", "",
         o["note"], "", "Positive class = future inactivity. Thresholds frozen on validation. Primary model: HistGradientBoosting (payment-free).", "",
         "| model | PR-AUC | ROC-AUC | precision | recall | F1 | accuracy | balanced acc | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = ["hist_gb", "random_forest", "logreg", "recency", "low_recent_activity", "always_predict_inactive", "majority_class_predict_active",
             "hist_gb__REFERENCE_72_features", "random_forest__REFERENCE_72_features", "logreg__REFERENCE_72_features", "recency__REFERENCE_original"]
    for k in order:
        x = r[k]
        cal = f"{x['brier']:.3f} | {x['ece']:.3f}" if "brier" in x else "- | -"
        L.append(f"| {k} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | {x['accuracy']:.3f} | {x['balanced_accuracy']:.3f} | {cal} |")
    for title, key, ref in (("payment-free models vs recency baseline", "payment_free_models_vs_recency", "recency"),
                            ("among payment-free models (reference: HistGB)", "among_payment_free_models_ref_hist_gb", "hist_gb"),
                            ("primary vs its 72-feature reference (reference: 72-feature HistGB)", "primary_vs_its_72_feature_reference", "hist_gb__REFERENCE_72")):
        b = o["paired_bootstrap"][key]
        L += ["", f"## Paired bootstrap, {b['resamples']} resamples: {title} (delta = model - {ref})", "",
              "| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |", "|---|---|---|---|"]
        for k, d in b["vs_reference"].items():
            f = lambda m: f"{d[m]['mean_delta']:+.3f} [{d[m]['ci95'][0]:+.3f}, {d[m]['ci95'][1]:+.3f}]{'' if d[m]['ci_excludes_zero'] else ' (CI includes 0)'}"
            L.append(f"| {k} | {f('pr_auc')} | {f('roc_auc')} | {f('f1')} |")
    p = r["hist_gb"]["confusion"]
    L += ["", f"Primary confusion matrix (tn/fp/fn/tp): {p['tn']} / {p['fp']} / {p['fn']} / {p['tp']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
