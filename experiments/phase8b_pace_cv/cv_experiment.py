"""Phase 8B: 5-fold stratified user-level CV on the primary TRAIN split (32,997 users), config A (68 payment-free features)
vs config B (68 + 18 pace features). Same folds, same HistGradientBoosting hyperparameters as the frozen primary model
(no tuning). Validation and test users are never loaded.

Threshold protocol (no selection bias): inside each outer fold, thresholds are chosen on out-of-fold probabilities of an INNER
4-fold CV run on the outer-training rows only, then applied to the outer-test fold predicted by a model fit on all outer-training
rows. The outer-test fold never influences a threshold. Operating points: fixed 0.5; max-F1 (the frozen model's rule);
max-accuracy; max-accuracy subject to recall >= 0.80 (inner OOF recall). 'oracle' = best accuracy on the outer fold itself
(optimistic, for context only).

Decision rule fixed BEFORE running: the pace features count as a genuine improvement only if mean paired delta(accuracy at the
inner-selected max-accuracy threshold) >= +0.005 AND mean delta ROC-AUC >= +0.005 AND both improve in >= 4 of 5 folds.
Otherwise stop (no further search).

Run: .venv\\Scripts\\python.exe experiments\\phase8b_pace_cv\\cv_experiment.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from ednet_risk.modeling.data import load_primary      # noqa: E402
from ednet_risk.modeling.models import make_pipeline   # noqa: E402
from pace_features import NEW_FEATURES                 # noqa: E402

FREEZE = json.loads((ROOT / "reports/phase4_validation/frozen_final.json").read_text(encoding="utf-8"))
HP = FREEZE["models"]["hist_gb"]["pipeline"]["hyperparameters"]
PARAMS = {"learning_rate": HP["learning_rate"], "max_leaf_nodes": HP["max_leaf_nodes"], "l2_regularization": HP["l2_regularization"],
          "max_iter": HP["max_iter"], "n_iter_no_change": HP["n_iter_no_change"]}
SEED, GRID = 42, np.round(np.arange(0.05, 0.9501, 0.005), 3)
POINTS = ("fixed_0.5", "max_f1", "max_acc", "acc_recall_ge_0.80")


def fit(X, y):
    return make_pipeline("hist_gb", PARAMS, SEED).fit(X, y)


def conf(y, flag):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    rec = tp / (tp + fn); tnr = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else float("nan")
    return dict(acc=(tp + tn) / len(y), bal_acc=(rec + tnr) / 2, precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if tp else 0.0, tn=tn, fp=fp, fn=fn, tp=tp)


def curve(y, p):
    """Vectorised accuracy / recall / F1 over GRID."""
    F = p[None, :] >= GRID[:, None]
    pos = y == 1
    tp = (F & pos).sum(1); fp = (F & ~pos).sum(1); tn = (~pos).sum() - fp
    acc = (tp + tn) / len(y)
    rec = tp / pos.sum(); prec = np.divide(tp, F.sum(1), out=np.zeros(len(GRID)), where=F.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(GRID)), where=(prec + rec) > 0)
    return acc, rec, f1


def pick(y, p):
    acc, rec, f1 = curve(y, p)
    ok = rec >= 0.80
    return {"fixed_0.5": 0.5, "max_f1": float(GRID[f1.argmax()]), "max_acc": float(GRID[acc.argmax()]),
            "acc_recall_ge_0.80": float(GRID[np.where(ok, acc, -1).argmax()]) if ok.any() else float(GRID[0])}


def oof(X, y, folds):
    out = np.zeros(len(y))
    for tr, te in folds.split(X, y):
        out[te] = fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return out


def main() -> int:
    t0 = time.time()
    XA, y = load_primary(("train",), ROOT / "data/features_nopay")                 # train rows only; test is unreachable
    XA = XA[FREEZE["feature_names"]]          # the table keeps 4 all-zero payment columns; the frozen model uses these 68, in this order
    assert XA.shape[1] == 68 and not XA.isna().any().any()
    pace = pd.read_parquet(HERE / "pace_train.parquet").set_index("user_id").loc[XA.index]
    XB = pd.concat([XA, pace[NEW_FEATURES]], axis=1)
    assert XB.shape[1] == 86 and XA.shape[1] == 68 and len(XA) == 32997 and XA.index.is_unique
    yv = y.to_numpy()
    cfg = {"A_68": XA, "B_68_plus_pace": XB}
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = {k: [] for k in cfg}
    pooled = {k: {"p": np.zeros(len(y)), "flag": {pt: np.zeros(len(y), bool) for pt in POINTS}} for k in cfg}
    imp = []
    for f, (tr, te) in enumerate(outer.split(XA, y), 1):
        inner = StratifiedKFold(4, shuffle=True, random_state=SEED + 1)           # same inner folds for A and B
        for k, X in cfg.items():
            Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], yv[te]
            thr = pick(ytr.to_numpy(), oof(Xtr, ytr, inner))                        # chosen without touching the outer-test fold
            model = fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            acc_o, _, _ = curve(yte, p)
            row = {"fold": f, "n_test": len(te), "roc_auc": float(roc_auc_score(yte, p)), "pr_auc": float(average_precision_score(yte, p)),
                   "n_iter": int(model[-1].n_iter_), "oracle_max_acc_optimistic": float(acc_o.max()), "thresholds": thr, "points": {}}
            for pt in POINTS:
                flag = p >= thr[pt]
                row["points"][pt] = {**conf(yte, flag), "threshold": thr[pt]}
                pooled[k]["flag"][pt][te] = flag
            pooled[k]["p"][te] = p
            res[k].append(row)
            if k == "B_68_plus_pace":
                pi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=1)
                imp.append(pd.Series(pi.importances_mean, index=X.columns))
        print(f"outer fold {f}/5 done ({time.time() - t0:.0f}s)  A acc(max_acc)={res['A_68'][-1]['points']['max_acc']['acc']:.4f} "
              f"B={res['B_68_plus_pace'][-1]['points']['max_acc']['acc']:.4f}", flush=True)

    # ---- paired comparison ----
    def metric(k, name, pt=None):
        return np.array([r[name] if pt is None else r["points"][pt][name] for r in res[k]])
    paired = {}
    for name, pt in [("roc_auc", None), ("pr_auc", None)] + [(m, pt) for pt in POINTS for m in ("acc", "bal_acc", "precision", "recall", "f1")]:
        d = metric("B_68_plus_pace", name, pt) - metric("A_68", name, pt)
        paired[f"{name}@{pt}" if pt else name] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "per_fold": d.round(5).tolist(),
                                                  "folds_improved": int((d > 0).sum())}
    # paired bootstrap over users on the pooled out-of-fold predictions (resamples test users only; folds are not independent)
    rng = np.random.default_rng(SEED); boot = {"roc_auc": [], "pr_auc": [], "acc@max_acc": [], "acc@fixed_0.5": []}
    pa, pb = pooled["A_68"], pooled["B_68_plus_pace"]
    for _ in range(1000):
        i = rng.integers(0, len(yv), len(yv)); yi = yv[i]
        boot["roc_auc"].append(roc_auc_score(yi, pb["p"][i]) - roc_auc_score(yi, pa["p"][i]))
        boot["pr_auc"].append(average_precision_score(yi, pb["p"][i]) - average_precision_score(yi, pa["p"][i]))
        for pt in ("max_acc", "fixed_0.5"):
            boot[f"acc@{pt}"].append(((pb["flag"][pt][i]) == (yi == 1)).mean() - ((pa["flag"][pt][i]) == (yi == 1)).mean())
    boot = {k: {"mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in boot.items()}

    pooled_conf = {k: {pt: conf(yv, pooled[k]["flag"][pt]) for pt in POINTS} for k in cfg}
    pooled_auc = {k: {"roc_auc": float(roc_auc_score(yv, pooled[k]["p"])), "pr_auc": float(average_precision_score(yv, pooled[k]["p"]))} for k in cfg}

    # ---- integrity checks ----
    uni = {c: float(roc_auc_score(yv, XB[c])) for c in NEW_FEATURES}                      # descriptive only, no selection
    ys = np.random.default_rng(7).permutation(yv)                                         # double permutation: train and test labels both shuffled
    perm = [float(roc_auc_score(ys[te], fit(XB.iloc[tr], pd.Series(ys[tr])).predict_proba(XB.iloc[te])[:, 1])) for tr, te in outer.split(XB, y)]
    imp_mean = pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)

    rule = {"acc_delta_mean": paired["acc@max_acc"]["mean"], "roc_delta_mean": paired["roc_auc"]["mean"],
            "acc_folds_improved": paired["acc@max_acc"]["folds_improved"], "roc_folds_improved": paired["roc_auc"]["folds_improved"]}
    rule["meets_prespecified_rule"] = bool(rule["acc_delta_mean"] >= 0.005 and rule["roc_delta_mean"] >= 0.005
                                           and rule["acc_folds_improved"] >= 4 and rule["roc_folds_improved"] >= 4)
    out = {"design": {"outer": "StratifiedKFold(5, shuffle, seed 42) on 32,997 primary TRAIN users", "inner": "StratifiedKFold(4, seed 43) on outer-train, for thresholds",
                      "model": "HistGradientBoosting, frozen hyperparameters (not tuned)", "params": PARAMS, "n_features": {k: v.shape[1] for k, v in cfg.items()},
                      "new_features": NEW_FEATURES, "prevalence_inactive": float(yv.mean()), "majority_accuracy": float(1 - yv.mean())},
           "per_fold": res, "paired_delta_B_minus_A": paired, "paired_bootstrap_pooled_oof": boot, "pooled_oof_confusion": pooled_conf,
           "pooled_oof_auc": pooled_auc, "decision_rule": rule,
           "integrity": {"new_feature_univariate_auc_train": uni, "double_label_permutation_roc_auc_B": perm,
                         "permutation_importance_B_top15": imp_mean.head(15).round(5).to_dict(),
                         "permutation_importance_new_features": imp_mean[NEW_FEATURES].round(5).to_dict()},
           "runtime_s": time.time() - t0}
    (HERE / "cv_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("paired_delta_B_minus_A", "paired_bootstrap_pooled_oof", "decision_rule", "pooled_oof_auc")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
