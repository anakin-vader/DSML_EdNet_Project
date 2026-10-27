"""Phase 6a: small aggregate tables for the dashboard, computed from the real processed data (no model is trained).

    .\\tasks.ps1 run -m ednet_risk.pipeline.phase6_aggregates

Writes reports/phase6_dashboard/aggregates.json (a few tens of KB):
- population histograms from the full user summary (all 297,915 students);
- primary-cohort behaviour tables from the TRAIN split only (so no validation/test label is described);
- precision-recall / ROC curve points of the frozen payment-free models on the VALIDATION split (the one-time test
  evaluation stored scalar metrics and reliability bins, not per-student scores, and is not rerun).
`load_primary` refuses the test split, so this script cannot read it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from ..config import PROJECT_ROOT, data_dir
from ..data.schema import MS_PER_DAY
from ..modeling.data import load_primary
from ..modeling.predict import load_bundle, predict

OUT = PROJECT_ROOT / "reports" / "phase6_dashboard"
MODELS = ("hist_gb", "random_forest", "logreg")


def binned(values: pd.Series, edges: list[float], labels: list[str]) -> list[dict]:
    cut = pd.cut(values, bins=edges, labels=labels, right=False)
    c = cut.value_counts().reindex(labels)
    return [{"bin": l, "count": int(n), "share": float(n / len(values))} for l, n in c.items()]


def rate_by(x: pd.Series, y: pd.Series, edges: list[float], labels: list[str]) -> list[dict]:
    cut = pd.cut(x, bins=edges, labels=labels, right=False)
    g = pd.DataFrame({"b": cut, "y": y.to_numpy()}).groupby("b", observed=False)["y"].agg(["size", "mean"])
    return [{"bin": str(k), "users": int(r["size"]), "inactive_rate": None if r["size"] == 0 else float(r["mean"])} for k, r in g.iterrows()]


def curve_points(y: np.ndarray, s: np.ndarray, n: int = 120) -> dict:
    p, r, _ = precision_recall_curve(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    pi, fi = np.unique(np.linspace(0, len(p) - 1, n).astype(int)), np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"pr": {"recall": r[pi].round(5).tolist(), "precision": p[pi].round(5).tolist()},
            "roc": {"fpr": fpr[fi].round(5).tolist(), "tpr": tpr[fi].round(5).tolist()}}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    feats_dir = data_dir() / "features_nopay"

    # ---- whole population (descriptive; no labels involved) ----
    u = pd.read_parquet(data_dir() / "full" / "user_summary.parquet")
    u = u[u["issue"].fillna("") == ""]
    span_d = (u["last_ts"] - u["first_ts"]) / MS_PER_DAY
    population = {
        "students": int(len(u)), "events": int(u["n_events"].sum()),
        "events_per_student": binned(u["n_events"], [1, 5, 10, 20, 50, 100, 500, 1000, np.inf],
                                     ["1-4", "5-9", "10-19", "20-49", "50-99", "100-499", "500-999", "1000+"]),
        "activity_span": binned(span_d, [0, 1 / 24, 1, 3, 7, 14, 30, 90, np.inf],
                                ["< 1 hour", "1 h - 1 day", "1-3 days", "3-7 days", "1-2 weeks", "2-4 weeks", "1-3 months", "3+ months"]),
        "calendar_days_with_activity": binned(u["active_days"], [1, 2, 3, 4, 6, 11, 31, np.inf],
                                              ["1", "2", "3", "4-5", "6-10", "11-30", "31+"]),
        "share_single_calendar_day": float((u["active_days"] == 1).mean()),
        "median_events": float(u["n_events"].median()), "median_span_minutes": float(span_d.median() * 1440),
    }

    # ---- primary cohort, TRAIN split only ----
    X, y = load_primary(("train",), feats_dir)
    cohort = {
        "split": "train", "students": int(len(X)), "inactive_rate": float(y.mean()),
        "inactive_by_active_days": rate_by(X["n_active_days"], y, [2, 3, 4, 5, 6, 8], ["2", "3", "4", "5", "6-7"]),
        "inactive_by_recency": rate_by(X["recency_days"], y, [0, 1, 2, 3, 4, 5, 6, 7.01],
                                       ["< 1 d", "1-2 d", "2-3 d", "3-4 d", "4-5 d", "5-6 d", "6-7 d"]),
        "inactive_by_events": rate_by(X["n_events"], y, [5, 10, 20, 50, 100, 500, np.inf], ["5-9", "10-19", "20-49", "50-99", "100-499", "500+"]),
        "inactive_by_sessions": rate_by(X["n_sessions"], y, [1, 2, 3, 4, 6, np.inf], ["1", "2", "3", "4-5", "6+"]),
        "recency_distribution": {"edges_days": np.arange(0, 7.5, 0.5).tolist(),
                                 "active": np.histogram(X.loc[y == 0, "recency_days"], bins=np.arange(0, 7.5, 0.5))[0].tolist(),
                                 "inactive": np.histogram(X.loc[y == 1, "recency_days"], bins=np.arange(0, 7.5, 0.5))[0].tolist()},
    }
    feat_cols = ["n_events", "n_active_days", "n_sessions", "active_minutes", "recency_days", "n_distinct_items",
                 "max_intersession_gap_hours", "share_item_question", "submit_per_enter"]
    cohort["feature_quantiles_by_class"] = {
        c: {cls: {str(q): float(X.loc[y == v, c].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
            for cls, v in (("still_active", 0), ("future_inactive", 1))} for c in feat_cols}

    # ---- validation curves of the frozen payment-free models ----
    Xv, yv = load_primary(("val",), feats_dir)
    manifest = json.loads((PROJECT_ROOT / "models" / "final" / "manifest.json").read_text(encoding="utf-8"))
    curves = {"split": "validation", "n": int(len(yv)), "prevalence": float(yv.mean())}
    for n in MODELS:
        b = load_bundle(PROJECT_ROOT / manifest["bundles"][n])
        curves[n] = curve_points(yv.to_numpy(), predict(b, Xv[b["feature_names"]])["p_inactive"].to_numpy())
    curves["recency"] = curve_points(yv.to_numpy(), Xv["recency_days"].to_numpy(float))

    out = {"note": "Aggregates of real processed data; population = all students, cohort tables = primary train split, "
                   "curves = validation split. No held-out test row is read.",
           "population": population, "primary_cohort_train": cohort, "validation_curves": curves}
    (OUT / "aggregates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'aggregates.json'} ({(OUT / 'aggregates.json').stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
