"""Phase 4 (validation stage): fit Logistic Regression, Random Forest and HistGradientBoosting on the primary cohort's
TRAIN split, select hyperparameters and freeze decision thresholds on the VALIDATION split, and write models + reports.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase4_train

The test split is never loaded here (`load_primary` refuses it). Models stay fitted on train only (no refit on train+val),
so the frozen thresholds remain valid for the later one-time test evaluation.
Outputs: models/primary_v1/*.joblib (git-ignored), reports/phase4_validation/{metrics.json,grid_results.json,
comparison.md,frozen.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from ..config import PROJECT_ROOT, data_dir, load_config
from ..modeling.data import load_primary
from ..modeling.evaluate import (best_f1_threshold, calibration, paired_bootstrap, ranking_metrics, threshold_metrics,
                                 tradeoff)
from ..modeling.models import MODEL_NAMES, expand_grid, make_pipeline
from ..modeling.predict import load_bundle, predict, save_bundle

BASELINES = ("recency", "low_recent_activity")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def baseline_scores(X: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"recency": X["recency_days"].to_numpy(float), "low_recent_activity": -X["n_last24h"].to_numpy(float)}


def fit_score(name, params, seed, skew, Xtr, ytr, Xva):
    pipe = make_pipeline(name, params, seed, skew).fit(Xtr.to_numpy(float), ytr.to_numpy())
    return pipe, pipe.predict_proba(Xva.to_numpy(float))[:, 1]


def select(name: str, cfg: dict, Xtr, ytr, Xva, yva, seed: int) -> tuple[dict, list[dict]]:
    rows = []
    for i, params in enumerate(expand_grid(name, cfg["training"][name])):
        t0 = time.time()
        _, s = fit_score(name, params, seed, cfg["training"]["skew_threshold"], Xtr, ytr, Xva)
        m = ranking_metrics(yva, s)
        rows.append({"model": name, "params": params, **m, "fit_seconds": round(time.time() - t0, 1)})
        print(f"  {name} {i + 1}: {params} val PR-AUC {m['pr_auc']:.4f} ROC-AUC {m['roc_auc']:.4f} ({rows[-1]['fit_seconds']}s)", flush=True)
    best = max(rows, key=lambda r: (round(r["pr_auc"], 10), r["roc_auc"]))
    return best, rows


def leakage_and_repro_checks(cfg, seed, best, Xtr, ytr, Xva, yva, bundles, tmp: Path) -> dict:
    skew, out = cfg["training"]["skew_threshold"], {}
    out["train_val_users_disjoint"] = bool(len(set(Xtr.index) & set(Xva.index)) == 0)
    out["test_rows_loaded"] = 0                      # load_primary was only asked for train and val

    # 1) double label permutation (train AND val shuffled independently, 3 seeds): a clean pipeline scores ~0.5 on val.
    #    Detects train/val contamination in the pipeline; it cannot detect label information inside the features
    #    (that is covered by the future-perturbation unit tests and the single-feature scan).
    perm = {n: [] for n in MODEL_NAMES}
    for k in range(3):
        rng = np.random.default_rng(seed + k)
        ytr_p = pd.Series(rng.permutation(ytr.to_numpy()), index=ytr.index)
        yva_p = rng.permutation(yva.to_numpy())
        for name in MODEL_NAMES:
            _, s = fit_score(name, best[name]["params"], seed, skew, Xtr, ytr_p, Xva)
            perm[name].append(ranking_metrics(yva_p, s)["roc_auc"])
    out["double_label_permutation_val_roc_auc"] = {n: {"values": v, "mean": float(np.mean(v))} for n, v in perm.items()}
    out["double_label_permutation_val_roc_auc"]["expected"] = "~0.5 (sd ~0.007 at this validation size)"

    # 2) learned preprocessing comes from TRAIN rows only
    pipe = bundles["logreg"]["pipeline"]
    log_cols = pipe.named_steps["log"].columns_
    tr_log = pipe.named_steps["log"].transform(Xtr.to_numpy(float))
    va_log = pipe.named_steps["log"].transform(Xva.to_numpy(float))
    sc = pipe.named_steps["scale"]
    out["scaler_mean_equals_train_mean"] = bool(np.allclose(sc.mean_, tr_log.mean(axis=0)))
    out["scaler_mean_differs_from_val_mean"] = bool(not np.allclose(sc.mean_, va_log.mean(axis=0)))
    out["logreg_log1p_columns"] = [Xtr.columns[i] for i in log_cols]

    # 3) bit-exact reproducibility: refit each selected config and compare validation probabilities
    repro = {}
    for name in MODEL_NAMES:
        _, s2 = fit_score(name, best[name]["params"], seed, skew, Xtr, ytr, Xva)
        s1 = bundles[name]["pipeline"].predict_proba(Xva.to_numpy(float))[:, 1]
        repro[name] = {"max_abs_diff": float(np.abs(s1 - s2).max())}
    out["refit_reproducibility"] = repro

    # 4) a saved model loads in a fresh process (as the dashboard will) and predicts identically
    sample = Xva.iloc[:300]
    sample.to_parquet(tmp / "sample.parquet")
    load_check = {}
    code = ("import sys, json, pandas as pd; from ednet_risk.modeling.predict import load_bundle, predict;"
            "b = load_bundle(sys.argv[1]); X = pd.read_parquet(sys.argv[2]); print(json.dumps(predict(b, X)['p_inactive'].tolist()))")
    for name in MODEL_NAMES:
        env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
        res = subprocess.run([sys.executable, "-c", code, str(tmp / f"{name}.joblib"), str(tmp / "sample.parquet")],
                             capture_output=True, text=True, env=env, check=True)
        fresh = np.array(json.loads(res.stdout))
        local = predict(bundles[name], sample)["p_inactive"].to_numpy()
        load_check[name] = {"max_abs_diff": float(np.abs(fresh - local).max())}
    out["fresh_process_load"] = load_check
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=data_dir() / "features")
    ap.add_argument("--models-out", type=Path, default=PROJECT_ROOT / "models" / "primary_v1")
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "phase4_validation")
    args = ap.parse_args(argv)
    cfg = load_config()
    seed, t = cfg["split"]["seed"], cfg["target"]

    Xtr, ytr = load_primary(("train",), args.features)
    Xva, yva = load_primary(("val",), args.features)
    assert list(Xtr.columns) == list(Xva.columns)
    feature_names = list(Xtr.columns)
    print(f"train {len(Xtr)} users ({ytr.mean():.3%} inactive) | val {len(Xva)} users ({yva.mean():.3%} inactive) | "
          f"{len(feature_names)} features", flush=True)

    # ---- hyperparameter selection on validation (train-fitted models only) ----
    best, grid = {}, []
    for name in MODEL_NAMES:
        print(f"[{name}]", flush=True)
        best[name], rows = select(name, cfg, Xtr, ytr, Xva, yva, seed)
        grid += rows

    # ---- final models, scores, frozen thresholds ----
    args.models_out.mkdir(parents=True, exist_ok=True)
    bundles, scores, thr = {}, {}, {}
    base = baseline_scores(Xva)
    for name in MODEL_NAMES:
        pipe, s = fit_score(name, best[name]["params"], seed, cfg["training"]["skew_threshold"], Xtr, ytr, Xva)
        scores[name], thr[name] = s, best_f1_threshold(yva, s)
        bundles[name] = {"pipeline": pipe, "feature_names": feature_names, "threshold": thr[name]}
    for name in BASELINES:
        scores[name], thr[name] = base[name], best_f1_threshold(yva, base[name])

    results = {}
    for name in (*BASELINES, *MODEL_NAMES):
        results[name] = {**ranking_metrics(yva, scores[name]), "at_frozen_threshold": threshold_metrics(yva, scores[name], thr[name])}
        if name in MODEL_NAMES:
            results[name]["params"] = best[name]["params"]
            results[name]["calibration"] = calibration(yva, scores[name])
            results[name]["tradeoff"] = tradeoff(yva, scores[name])
    results["majority_class_predict_active"] = {**ranking_metrics(yva, np.zeros(len(yva))), "at_frozen_threshold": threshold_metrics(yva, np.zeros(len(yva)), np.inf)}
    results["always_predict_inactive"] = {**ranking_metrics(yva, np.ones(len(yva))), "at_frozen_threshold": threshold_metrics(yva, np.ones(len(yva)), -np.inf)}

    boot_scores = {k: scores[k] for k in ("recency", *MODEL_NAMES)}
    boot = paired_bootstrap(yva.to_numpy(), boot_scores, thr, "recency", cfg["training"]["bootstrap_resamples"], seed)

    # ---- interpretation on validation only ----
    top = max(MODEL_NAMES, key=lambda n: results[n]["pr_auc"])
    pi = permutation_importance(bundles[top]["pipeline"], Xva.to_numpy(float), yva.to_numpy(), scoring="average_precision",
                                n_repeats=3, random_state=seed, n_jobs=1)
    imp = sorted(zip(feature_names, pi.importances_mean, pi.importances_std), key=lambda r: -r[1])[:12]
    lr = bundles["logreg"]["pipeline"]
    coefs = sorted(zip(feature_names, lr.named_steps["clf"].coef_[0]), key=lambda r: -abs(r[1]))[:12]

    # ---- save models, run integrity checks on the saved artifacts ----
    meta_common = {"cohort": "primary", "K": t["observation_days"], "H": t["horizon_days"], "m": t["min_events"],
                   "min_active_days": t["min_active_days"], "positive_class": "future inactivity (no event in (anchor, anchor+H])",
                   "trained_on": "train split only", "seed": seed}
    for name in MODEL_NAMES:
        save_bundle(args.models_out / f"{name}.joblib", bundles[name]["pipeline"], feature_names, thr[name],
                    {**meta_common, "model": name, "params": best[name]["params"],
                     "val": {k: results[name][k] for k in ("roc_auc", "pr_auc")}})
    reloaded = {n: load_bundle(args.models_out / f"{n}.joblib") for n in MODEL_NAMES}
    with tempfile.TemporaryDirectory() as td:
        for n in MODEL_NAMES:
            (Path(td) / f"{n}.joblib").write_bytes((args.models_out / f"{n}.joblib").read_bytes())
        checks = leakage_and_repro_checks(cfg, seed, best, Xtr, ytr, Xva, yva, reloaded, Path(td))

    # ---- reports ----
    args.report.mkdir(parents=True, exist_ok=True)
    summary = json.loads((PROJECT_ROOT / "reports" / "phase3_features" / "summary.json").read_text(encoding="utf-8"))
    frozen = {
        "note": "Frozen on the validation split before the test split was touched. The final test evaluation must load "
                "these and must not change any value.",
        "selection_metric": "validation PR-AUC (tie-break ROC-AUC)", "threshold_rule": "max F1 on validation",
        "sklearn_version": sklearn.__version__, "seed": seed, "feature_names": feature_names,
        "features_content_hash": summary["features_content_hash"], "split": cfg["split"],
        "models": {n: {"params": best[n]["params"], "threshold": thr[n], "model_sha256": sha256(args.models_out / f"{n}.joblib")}
                   for n in MODEL_NAMES},
        "baselines": {n: {"threshold": thr[n]} for n in BASELINES},
    }
    metrics = {"split_sizes": {"train": len(Xtr), "val": len(Xva)}, "prevalence": {"train": float(ytr.mean()), "val": float(yva.mean())},
               "results": results, "paired_bootstrap_vs_recency_on_validation": boot,
               "best_model_by_val_pr_auc": top, "permutation_importance_val_top12": [{"feature": f, "mean": float(m), "std": float(s)} for f, m, s in imp],
               "logreg_coefficients_top12_standardised": [{"feature": f, "coef": float(c)} for f, c in coefs],
               "checks": checks,
               "caveat": "Hyperparameters and thresholds were selected on this same validation split, so these numbers are "
                         "optimistic estimates; the held-out test split gives the unbiased figure."}
    (args.report / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.report / "grid_results.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")
    (args.report / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    (args.report / "comparison.md").write_text(to_markdown(metrics), encoding="utf-8")
    print(to_markdown(metrics))
    return 0


def to_markdown(m: dict) -> str:
    r = m["results"]
    L = [f"# Phase 4 validation results (primary cohort; val n={m['split_sizes']['val']}, prevalence {m['prevalence']['val']:.3f})", "",
         m["caveat"], "", "Positive class = future inactivity. Thresholds maximise F1 on validation and are frozen.", "",
         "| model | PR-AUC | ROC-AUC | threshold | precision | recall | F1 | accuracy | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = ["recency", "low_recent_activity", "logreg", "random_forest", "hist_gb", "always_predict_inactive", "majority_class_predict_active"]
    for n in order:
        x, t = r[n], r[n]["at_frozen_threshold"]
        cal = x.get("calibration")
        thr = "-" if not np.isfinite(t["threshold"]) else f"{t['threshold']:.3f}"
        L.append(f"| {n} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {thr} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
                 f"{t['accuracy']:.3f} | {cal['brier']:.3f} | {cal['ece']:.3f} |" if cal else
                 f"| {n} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {thr} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {t['accuracy']:.3f} | - | - |")
    L += ["", f"## Paired bootstrap vs recency (validation, {m['paired_bootstrap_vs_recency_on_validation']['resamples']} resamples; informational)", "",
          "| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |", "|---|---|---|---|"]
    for n, d in m["paired_bootstrap_vs_recency_on_validation"]["vs_reference"].items():
        f = lambda k: f"{d[k]['mean_delta']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]{'' if d[k]['ci_excludes_zero'] else ' (CI includes 0)'}"
        L.append(f"| {n} | {f('pr_auc')} | {f('roc_auc')} | {f('f1')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
