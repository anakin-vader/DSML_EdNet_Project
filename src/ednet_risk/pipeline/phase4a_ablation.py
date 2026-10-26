"""Phase 4A: payment-feature ablation, validation split only.

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase3_features --cache data/full --out data/features_nopay \\
        --report reports/phase4a_payment_ablation/features_summary --exclude-payment      (builds the variant-B table)
    .\\tasks.ps1 run -m ednet_risk.pipeline.phase4a_ablation

Variant A drops the four explicit payment columns. Variant B also removes payment events from every other feature
(event counts, shares, sessions, recency, ...), keeping cohort, labels and splits identical. Models reuse the original
selected hyperparameters (no new search); each variant gets its own max-F1 validation threshold. The test split is never
loaded and the original models, thresholds and reports are only read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.inspection import permutation_importance

from ..config import PROJECT_ROOT, data_dir, load_config
from ..data.schema import ACTIONS, MS_PER_DAY
from ..features.behavior import PAYMENT_ACTIONS
from ..modeling.data import load_primary
from ..modeling.evaluate import best_f1_threshold, calibration, paired_bootstrap, ranking_metrics, threshold_metrics
from ..modeling.models import MODEL_NAMES
from ..modeling.predict import load_bundle, predict, save_bundle
from .phase4_train import fit_score, sha256

DIRECT = ["n_pay", "n_refund", "n_enroll_coupon", "n_payment_events"]


def describe(y, s, thr, with_cal=True) -> dict:
    out = {**ranking_metrics(y, s), **threshold_metrics(y, s, thr)}
    if with_cal:
        c = calibration(y, s)
        out.update(brier=c["brier"], ece=c["ece"])
    return out


def group_table(y: np.ndarray, s: np.ndarray, thr: float, payer: np.ndarray, is_prob: bool) -> dict:
    out = {}
    for g, m in (("payers", payer), ("non_payers", ~payer)):
        t = threshold_metrics(y[m], s[m], thr)
        out[g] = {"n": int(m.sum()), "inactive_rate": float(y[m].mean()), "roc_auc_within_group": ranking_metrics(y[m], s[m])["roc_auc"],
                  "flagged_rate": t["predicted_positive_rate"], "precision": t["precision"], "recall": t["recall"],
                  **({"mean_predicted": float(s[m].mean())} if is_prob else {})}
    out["flagged_rate_gap_nonpayer_minus_payer"] = out["non_payers"]["flagged_rate"] - out["payers"]["flagged_rate"]
    return out


def payment_timing(features_dir: Path, cache: Path) -> dict:
    """Descriptive only (primary users in train+val): when do payment events happen relative to the first event?"""
    coh = pd.read_parquet(features_dir / "cohort.parquet", columns=["user_id", "first_ts", "anchor_ts", "in_primary", "split"])
    coh = coh[coh["in_primary"] & coh["split"].isin(["train", "val"])].set_index("user_id")
    codes = [ACTIONS.index(a) + 1 for a in PAYMENT_ACTIONS]
    parts = []
    for f in sorted(cache.glob("chunk_*.events.parquet")):
        t = ds.dataset(f).to_table(columns=["user_id", "ts", "action"], filter=ds.field("action").isin(codes)).to_pandas()
        parts.append(t[t["user_id"].isin(coh.index)])
    ev = pd.concat(parts, ignore_index=True)
    ev = ev.join(coh[["first_ts", "anchor_ts"]], on="user_id")
    ev = ev[ev["ts"] <= ev["anchor_ts"]]                                   # inside the observation window only
    ev["hours_after_first"] = (ev["ts"] - ev["first_ts"]) / 3_600_000
    first_pay = ev[ev["action"] == ACTIONS.index("pay") + 1].groupby("user_id")["hours_after_first"].min()
    return {"users_considered": len(coh), "users_with_any_payment_event_in_window": int(ev["user_id"].nunique()),
            "users_with_pay_in_window": int(len(first_pay)),
            "first_pay_hours_after_first_event_quantiles": {str(q): float(first_pay.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "share_first_pay_within_1h_of_first_event": float((first_pay <= 1).mean()),
            "share_first_pay_on_day0": float((first_pay < 24).mean()),
            "share_first_pay_at_the_first_event": float((first_pay == 0).mean()),
            "payment_events_in_window": int(len(ev))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=data_dir() / "features")
    ap.add_argument("--features-nopay", type=Path, default=data_dir() / "features_nopay")
    ap.add_argument("--cache", type=Path, default=data_dir() / "full")
    ap.add_argument("--models", type=Path, default=PROJECT_ROOT / "models" / "primary_v1")
    ap.add_argument("--models-out", type=Path, default=PROJECT_ROOT / "models" / "ablation_nopay")
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "phase4a_payment_ablation")
    args = ap.parse_args(argv)
    cfg = load_config()
    seed, skew = cfg["split"]["seed"], cfg["training"]["skew_threshold"]
    val_dir = PROJECT_ROOT / "reports" / "phase4_validation"
    frozen = json.loads((val_dir / "frozen.json").read_text(encoding="utf-8"))
    orig_metrics = json.loads((val_dir / "metrics.json").read_text(encoding="utf-8"))

    # ---- originals are preserved: file hashes match the frozen record; validation numbers reproduce ----
    for n in MODEL_NAMES:
        assert sha256(args.models / f"{n}.joblib") == frozen["models"][n]["model_sha256"], f"original model {n} changed"

    Xtr, ytr = load_primary(("train",), args.features)
    Xva, yva = load_primary(("val",), args.features)
    XtrB, ytrB = load_primary(("train",), args.features_nopay)
    XvaB, yvaB = load_primary(("val",), args.features_nopay)
    assert (Xtr.index == XtrB.index).all() and (Xva.index == XvaB.index).all() and (ytr == ytrB).all() and (yva == yvaB).all(), \
        "cohort/labels/splits differ between the original and the payment-free table"
    payer = (Xva["n_payment_events"] > 0).to_numpy()
    y = yva.to_numpy()

    variants = {"A_drop_4_columns": (Xtr.drop(columns=DIRECT), Xva.drop(columns=DIRECT)),
                "B_payment_events_removed": (XtrB.drop(columns=DIRECT), XvaB.drop(columns=DIRECT))}
    assert all(set(DIRECT) & set(v[0].columns) == set() for v in variants.values())

    scores, thr, res, bundles = {}, {}, {}, {}
    for n in MODEL_NAMES:                                           # originals: loaded, never refit
        b = load_bundle(args.models / f"{n}.joblib")
        scores[n] = predict(b, Xva)["p_inactive"].to_numpy()
        thr[n] = frozen["models"][n]["threshold"]
        assert abs(ranking_metrics(y, scores[n])["pr_auc"] - orig_metrics["results"][n]["pr_auc"]) < 1e-9, f"original {n} no longer reproduces"
        res[n] = describe(y, scores[n], thr[n])
    scores["recency"], thr["recency"] = Xva["recency_days"].to_numpy(float), frozen["baselines"]["recency"]["threshold"]
    res["recency"] = describe(y, scores["recency"], thr["recency"], with_cal=False)
    scores["recency_B"] = XvaB["recency_days"].to_numpy(float)       # recency measured on learning events only
    thr["recency_B"] = best_f1_threshold(y, scores["recency_B"])
    res["recency_B"] = describe(y, scores["recency_B"], thr["recency_B"], with_cal=False)

    args.models_out.mkdir(parents=True, exist_ok=True)
    for vname, (Xt, Xv) in variants.items():
        for n in MODEL_NAMES:
            params = frozen["models"][n]["params"]                  # original selected hyperparameters, no new search
            pipe, s = fit_score(n, params, seed, skew, Xt, ytr, Xv)
            key = f"{n}__{vname}"
            scores[key], thr[key] = s, best_f1_threshold(y, s)
            res[key] = {**describe(y, s, thr[key]), "n_features": Xt.shape[1]}
            bundles[key] = (pipe, list(Xt.columns))
            save_bundle(args.models_out / f"{key}.joblib", pipe, list(Xt.columns), thr[key],
                        {"ablation": vname, "model": n, "params": params, "note": "validation-stage ablation, not frozen for test"})
            print(f"{key}: val PR-AUC {res[key]['pr_auc']:.4f} ROC-AUC {res[key]['roc_auc']:.4f} F1 {res[key]['f1']:.4f}", flush=True)

    # ---- paired bootstrap on validation: variant vs original model, and every model vs its matching recency ----
    nb = cfg["training"]["bootstrap_resamples"]
    boot_vs_orig = {n: paired_bootstrap(y, {n: scores[n], **{f"{n}__{v}": scores[f"{n}__{v}"] for v in variants}},
                                        {k: thr[k] for k in (n, *[f"{n}__{v}" for v in variants])}, n, nb, seed)["vs_reference"]
                    for n in MODEL_NAMES}
    ml_keys = [f"{n}__{v}" for v in variants for n in MODEL_NAMES]
    boot_vs_recency = {}
    for ref, keys in (("recency", list(MODEL_NAMES)), ("recency_B", ml_keys)):
        sc = {k: scores[k] for k in (ref, *keys)}
        boot_vs_recency[ref] = paired_bootstrap(y, sc, {k: thr[k] for k in sc}, ref, nb, seed)["vs_reference"]

    # ---- who is flagged: payers vs non-payers ----
    groups = {"inactive_rate_payers": float(y[payer].mean()), "inactive_rate_non_payers": float(y[~payer].mean()),
              "share_payers": float(payer.mean())}
    for k in ("hist_gb", "hist_gb__B_payment_events_removed", "logreg", "logreg__B_payment_events_removed", "recency", "recency_B"):
        groups[k] = group_table(y, scores[k], thr[k], payer, is_prob=k not in ("recency", "recency_B"))

    # ---- what drives the payment-free model; payment timing ----
    pipeB, namesB = bundles["hist_gb__B_payment_events_removed"]
    pi = permutation_importance(pipeB, variants["B_payment_events_removed"][1].to_numpy(float), y, scoring="average_precision",
                                n_repeats=3, random_state=seed, n_jobs=1)
    top = sorted(zip(namesB, pi.importances_mean), key=lambda r: -r[1])[:10]
    timing = payment_timing(args.features, args.cache)

    indirect = {"n_users_primary_with_payment_in_window": int((load_primary(("train", "val"), args.features)[0]["n_payment_events"] > 0).sum()),
                "note": "payment events also feed n_events, events_per_active_day, n_first/second_half, n_last24h/72h, n_day0, "
                        "max_events_in_a_day, every share_* denominator, share_src_*/share_platform_web (payment rows have no source/"
                        "platform), n_distinct_items, item_revisit_ratio, recency_days/last-event, session counts and gaps"}
    out = {"direct_payment_features": DIRECT, "indirect": indirect, "n_features": {"original": Xtr.shape[1], "variants": Xtr.shape[1] - len(DIRECT)},
           "hyperparameters": "original selected values reused (no new search)", "results_validation": res,
           "paired_bootstrap_variant_vs_original": boot_vs_orig, "paired_bootstrap_vs_recency": boot_vs_recency,
           "payer_groups_validation": groups, "payment_timing_train_val": timing,
           "top_permutation_importance_hist_gb_B": [{"feature": f, "mean": float(m)} for f, m in top],
           "originals_unchanged": {"model_sha256_match_frozen": True, "validation_metrics_reproduced": True},
           "caveat": "Validation-only comparison; variant thresholds are their own max-F1 on validation and are NOT frozen. "
                     "Test split untouched."}
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (args.report / "comparison.md").write_text(to_markdown(out), encoding="utf-8")
    print(to_markdown(out))
    return 0


def to_markdown(o: dict) -> str:
    r, bo = o["results_validation"], o["paired_bootstrap_variant_vs_original"]
    L = ["# Phase 4A payment ablation (validation split only)", "", o["caveat"], "",
         f"Direct payment features removed: {', '.join(o['direct_payment_features'])} ({o['n_features']['original']} -> {o['n_features']['variants']} features).", "",
         "| model | variant | PR-AUC | ROC-AUC | precision | recall | F1 | Brier | ECE | dPR-AUC vs original [95% CI] | dROC-AUC vs original [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in MODEL_NAMES:
        for v, key in (("original (72)", n), ("A: 4 columns dropped (68)", f"{n}__A_drop_4_columns"), ("B: payment events removed (68)", f"{n}__B_payment_events_removed")):
            x = r[key]
            if key == n:
                d1 = d2 = "-"
            else:
                b = bo[n][key]
                f = lambda k: f"{b[k]['mean_delta']:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]"
                d1, d2 = f("pr_auc"), f("roc_auc")
            L.append(f"| {n} | {v} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | {x['brier']:.3f} | {x['ece']:.3f} | {d1} | {d2} |")
    for k, lab in (("recency", "recency (original)"), ("recency_B", "recency on learning events only")):
        x = r[k]
        L.append(f"| baseline | {lab} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | - | - | - | - |")
    g = o["payer_groups_validation"]
    L += ["", f"## Payers vs non-payers (validation; payers {g['share_payers']:.1%}, inactive {g['inactive_rate_payers']:.1%} vs {g['inactive_rate_non_payers']:.1%})", "",
          "| model | group | n | flagged | precision | recall | within-group ROC-AUC | mean predicted |", "|---|---|---|---|---|---|---|---|"]
    for k in ("hist_gb", "hist_gb__B_payment_events_removed", "recency", "recency_B"):
        for grp in ("payers", "non_payers"):
            x = g[k][grp]
            L.append(f"| {k} | {grp} | {x['n']} | {x['flagged_rate']:.3f} | {x['precision']:.3f} | {x['recall']:.3f} | {x['roc_auc_within_group']:.3f} | {x.get('mean_predicted', float('nan')):.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
