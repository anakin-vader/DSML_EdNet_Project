"""Rule-based inactivity baselines (no fitted parameters except a validation-chosen threshold).

Scores are "higher = more likely future-inactive". Both use only window (<= anchor) information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

SCORES = {
    "recency_days": lambda t: t["recency_days"].to_numpy(dtype=float),      # days since last event at the anchor
    "low_recent_activity": lambda t: -t["n_last24h"].to_numpy(dtype=float),  # few events in final 24h of window
}


def _bootstrap_ci(y, s, fn, n_boot: int, rng) -> list[float]:
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def evaluate_rule(y: np.ndarray, score: np.ndarray, seed: int = 42, n_boot: int = 300) -> dict:
    """Threshold-free AUCs on all eligible users (no fitting, so no leakage), plus a leakage-safe threshold metric:
    threshold chosen to maximise F1 on a validation split, metrics reported on the held-out test split."""
    y = np.asarray(y)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if min(n_pos, n_neg) < 10:
        return {"status": "insufficient_class_counts", "n_pos": n_pos, "n_neg": n_neg}
    rng = np.random.default_rng(seed)
    out = {
        "status": "ok", "prevalence_pr_auc_floor": n_pos / len(y),
        "roc_auc": float(roc_auc_score(y, score)), "roc_auc_ci95": _bootstrap_ci(y, score, roc_auc_score, n_boot, rng),
        "pr_auc": float(average_precision_score(y, score)),
        "pr_auc_ci95": _bootstrap_ci(y, score, average_precision_score, n_boot, rng),
    }
    idx = np.arange(len(y))
    try:
        val_i, test_i = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
    except ValueError:
        return out
    cand = np.unique(score[val_i])
    f1s = [f1_score(y[val_i], score[val_i] >= c, zero_division=0) for c in cand]
    thr = float(cand[int(np.argmax(f1s))])
    pred = score[test_i] >= thr
    tn, fp, fn_, tp = confusion_matrix(y[test_i], pred, labels=[0, 1]).ravel()
    out["threshold_on_validation"] = {
        "threshold": thr, "test_n": int(len(test_i)), "precision": float(precision_score(y[test_i], pred, zero_division=0)),
        "recall": float(recall_score(y[test_i], pred, zero_division=0)), "f1": float(f1_score(y[test_i], pred, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn_), "tp": int(tp)},
    }
    return out


def recency_bucket_table(t: pd.DataFrame) -> list[dict]:
    """Positive rate by recency at the anchor: shows where the label is (not) determined by recency."""
    bins = [-0.001, 1, 3, 7, np.inf]
    labels = ["<=1d", "1-3d", "3-7d", ">7d"]
    b = pd.cut(t["recency_days"], bins=bins, labels=labels)
    g = t.groupby(b, observed=False)["label"].agg(["size", "mean"])
    return [{"recency": str(k), "users": int(r["size"]), "positive_rate": None if r["size"] == 0 else float(r["mean"])}
            for k, r in g.iterrows()]
