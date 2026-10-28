"""Phase 8A: validation-only threshold / accuracy audit of the FROZEN models. NOT a release artifact.

Read-only with respect to the project: loads the frozen bundles (hash-checked against frozen_final.json), scores the
VALIDATION rows only (load_primary refuses the test split), and writes only into this folder. Nothing is fitted.
Run: .venv\\Scripts\\python.exe experiments\\phase8a_val_audit\\audit.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ednet_risk.modeling.data import load_primary          # noqa: E402
from ednet_risk.modeling.predict import load_bundle, predict  # noqa: E402

OUT = Path(__file__).resolve().parent
FREEZE = json.loads((ROOT / "reports/phase4_validation/frozen_final.json").read_text(encoding="utf-8"))
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protected_hashes() -> dict[str, str]:
    files = [p for d in ("reports", "models", "config") for p in (ROOT / d).rglob("*") if p.is_file()]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def conf(y: np.ndarray, flag: np.ndarray) -> dict:
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    n = len(y)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn); tnr = tn / (tn + fp)
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return dict(acc=(tp + tn) / n, bal_acc=(rec + tnr) / 2, precision=prec, recall=rec, f1=f1,
                fpr=fp / (fp + tn), fnr=fn / (fn + tp), flagged=(tp + fp) / n, tn=tn, fp=fp, fn=fn, tp=tp)


def sweep(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([{"threshold": float(t), **conf(y, p >= t)} for t in grid])


def required_auc(prev: float, target_acc: float) -> float:
    """AUC of an equal-variance binormal score whose best-threshold accuracy equals target_acc (a rough yardstick)."""
    lo, hi = 0.0, 6.0
    ts = np.linspace(-6, 10, 4001)
    for _ in range(60):
        d = (lo + hi) / 2
        acc = (prev * (1 - norm.cdf(ts - d)) + (1 - prev) * norm.cdf(ts)).max()   # pos ~ N(d,1), neg ~ N(0,1)
        lo, hi = (d, hi) if acc < target_acc else (lo, d)
    return float(norm.cdf(d / np.sqrt(2)))


def main() -> int:
    before = protected_hashes()
    Xv, yv = load_primary(("val",), ROOT / "data/features_nopay")       # test split cannot be loaded here
    y = yv.to_numpy()
    prev = float(y.mean())
    out: dict = {"n_val": int(len(y)), "prevalence_inactive": prev, "majority_class_accuracy": 1 - prev,
                 "always_inactive_accuracy": prev, "models": {}}
    grid = np.round(np.arange(0.05, 0.9501, 0.005), 3)
    rng = np.random.default_rng(SEED)

    cases = {m: (ROOT / FREEZE["models"][m]["bundle"], FREEZE["models"][m]["sha256"], Xv, "primary_68")
             for m in ("logreg", "random_forest", "hist_gb")}
    for m in cases:
        path, want, X, tag = cases[m]
        assert sha(path) == want, f"{m}: bundle hash differs from the freeze"
        b = load_bundle(path)
        assert b["feature_names"] == FREEZE["feature_names"] and abs(b["threshold"] - FREEZE["models"][m]["threshold"]) < 1e-12
        p = predict(b, X)["p_inactive"].to_numpy()
        frozen_thr = b["threshold"]
        sw = sweep(y, p, grid)
        sw.to_csv(OUT / f"sweep_val_{m}.csv", index=False)
        at_frozen = conf(y, p >= frozen_thr)
        i_max = sw["acc"].idxmax()
        ok = sw[sw["recall"] >= 0.80]
        i_r80 = ok["acc"].idxmax()
        plateau = sw[sw["acc"] >= sw["acc"].max() - 0.002]["threshold"]

        # How optimistic is "pick the best-accuracy threshold on val and report val"? Choose on one half, score the other.
        gaps = []
        for _ in range(200):
            idx = rng.permutation(len(y)); a, c = idx[:len(y) // 2], idx[len(y) // 2:]
            s = sweep(y[a], p[a], grid); t = s.loc[s["acc"].idxmax(), "threshold"]
            gaps.append(conf(y[c], p[c] >= t)["acc"])
        # accuracy when the model is allowed to abstain on the least-certain students (diagnostic only)
        conf_ = np.abs(p - 0.5)
        sel = {}
        for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            keep = conf_ >= np.quantile(conf_, 1 - cov)
            sel[str(cov)] = float(((p[keep] >= 0.5) == (y[keep] == 1)).mean())
        out["models"][m] = {
            "val_pr_auc": float(average_precision_score(y, p)), "val_roc_auc": float(roc_auc_score(y, p)),
            "frozen_threshold": frozen_thr, "at_frozen_threshold": at_frozen,
            "max_accuracy": {"threshold": float(sw.loc[i_max, "threshold"]), **sw.loc[i_max].drop("threshold").to_dict(),
                             "plateau_threshold_range_within_0.002": [float(plateau.min()), float(plateau.max())]},
            "best_accuracy_recall_ge_0.80": {"threshold": float(sw.loc[i_r80, "threshold"]), **sw.loc[i_r80].drop("threshold").to_dict()},
            "max_f1": {"threshold": float(sw.loc[sw["f1"].idxmax(), "threshold"]), **sw.loc[sw["f1"].idxmax()].drop("threshold").to_dict()},
            "max_balanced_accuracy": {"threshold": float(sw.loc[sw["bal_acc"].idxmax(), "threshold"]),
                                      **sw.loc[sw["bal_acc"].idxmax()].drop("threshold").to_dict()},
            "split_half_honest_accuracy_mean_sd": [float(np.mean(gaps)), float(np.std(gaps))],
            "accuracy_at_p0.5": conf(y, p >= 0.5)["acc"],
            "selective_accuracy_by_coverage_at_p0.5": sel,
            "share_val_with_p_in_0.35_0.65": float(((p > 0.35) & (p < 0.65)).mean()),
        }
        if m == "hist_gb":
            np.save(OUT / "val_p_hist_gb.npy", p)
            rec = Xv["recency_days"].to_numpy()
            bands = pd.cut(rec, [-1e-9, 1, 2, 3, 5, 7.01], labels=["<1d", "1-2d", "2-3d", "3-5d", "5-7d"])
            out["hist_gb_by_recency_band"] = {
                str(k): {"n": int(len(g)), "inactive_rate": float(y[g.index].mean()),
                         "acc_at_frozen_thr": float(((p[g.index] >= frozen_thr) == (y[g.index] == 1)).mean()),
                         "acc_at_p0.5": float(((p[g.index] >= .5) == (y[g.index] == 1)).mean())}
                for k, g in pd.Series(np.arange(len(y))).groupby(bands, observed=True)}

    # Reference only: the 72-feature payment-inclusive models (NOT a candidate for primary).
    Xv72, yv72 = load_primary(("val",), ROOT / "data/features")
    assert (yv72.index == yv.index).all()
    for m, ref in FREEZE["reference_models_72_features"].items():
        path = ROOT / ref["bundle"]; assert sha(path) == ref["sha256"]
        b = load_bundle(path); p = predict(b, Xv72)["p_inactive"].to_numpy()
        sw = sweep(y, p, grid); ok = sw[sw["recall"] >= 0.80]
        out.setdefault("reference_72_feature", {})[m] = {
            "val_pr_auc": float(average_precision_score(y, p)), "frozen_threshold": b["threshold"],
            "acc_at_frozen_threshold": conf(y, p >= b["threshold"])["acc"],
            "max_accuracy": float(sw["acc"].max()), "max_accuracy_threshold": float(sw.loc[sw["acc"].idxmax(), "threshold"]),
            "best_accuracy_recall_ge_0.80": float(ok["acc"].max())}

    out["yardstick"] = {"binormal_auc_needed_for_accuracy_0.80": required_auc(prev, 0.80),
                        "binormal_auc_needed_for_accuracy_0.75": required_auc(prev, 0.75),
                        "note": "equal-variance binormal approximation; rough guide only"}

    after = protected_hashes()
    out["protected_files"] = {"n": len(before), "changed": [k for k in before if before[k] != after.get(k)],
                              "added": [k for k in after if k not in before], "removed": [k for k in before if k not in after]}
    (OUT / "summary_val.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
