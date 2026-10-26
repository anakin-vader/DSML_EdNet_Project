"""Metrics shared by validation now and the one-time test evaluation later. Positive class = future-inactive (1).
A score is "higher = more likely future-inactive"; a prediction is `score >= threshold`."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)


def ranking_metrics(y, score) -> dict:
    y = np.asarray(y)
    if np.ptp(score) == 0:                      # constant score (e.g. a majority-class rule): no ranking information
        return {"roc_auc": 0.5, "pr_auc": float(y.mean())}
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score))}


def best_f1_threshold(y, score) -> float:
    """Threshold maximising F1 on (y, score); ties between equal-F1 thresholds resolve to the higher threshold."""
    p, r, thr = precision_recall_curve(y, score)
    f1 = np.where(p[:-1] + r[:-1] > 0, 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12), 0.0)
    return float(thr[len(f1) - 1 - int(np.argmax(f1[::-1]))])


def threshold_metrics(y, score, thr: float) -> dict:
    y, pred = np.asarray(y), np.asarray(score) >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "predicted_positive_rate": float(pred.mean()), "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def calibration(y, prob, bins: int = 10) -> dict:
    """Brier score, expected calibration error and a reliability table over equal-count bins."""
    y, prob = np.asarray(y), np.asarray(prob, dtype=float)
    order = np.argsort(prob, kind="stable")
    table, ece = [], 0.0
    for idx in np.array_split(order, bins):
        mp, fr = float(prob[idx].mean()), float(y[idx].mean())
        table.append({"n": int(len(idx)), "mean_predicted": mp, "observed_rate": fr})
        ece += len(idx) / len(y) * abs(mp - fr)
    return {"brier": float(brier_score_loss(y, prob)), "ece": float(ece), "reliability": table}


def tradeoff(y, score, grid: int = 9) -> list[dict]:
    """Precision/recall/F1 and share flagged at score quantiles: what moving the threshold buys and costs."""
    out = []
    for q in np.linspace(0.1, 0.9, grid):
        out.append({"quantile": round(float(q), 2), **threshold_metrics(y, score, float(np.quantile(score, q)))})
    return out


def paired_bootstrap(y, scores: dict[str, np.ndarray], thresholds: dict[str, float], ref: str, n: int, seed: int) -> dict:
    """Same resampled rows for every model: delta (model - ref) in ROC-AUC, PR-AUC and F1-at-threshold, 95% percentile CI."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    names = [k for k in scores if k != ref]
    deltas = {k: {"roc_auc": [], "pr_auc": [], "f1": []} for k in names}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        base = ranking_metrics(y[i], scores[ref][i])
        base_f1 = f1_score(y[i], scores[ref][i] >= thresholds[ref], zero_division=0)
        for k in names:
            m = ranking_metrics(y[i], scores[k][i])
            deltas[k]["roc_auc"].append(m["roc_auc"] - base["roc_auc"])
            deltas[k]["pr_auc"].append(m["pr_auc"] - base["pr_auc"])
            deltas[k]["f1"].append(f1_score(y[i], scores[k][i] >= thresholds[k], zero_division=0) - base_f1)
    res = {}
    for k in names:
        res[k] = {}
        for metric, v in deltas[k].items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            res[k][metric] = {"mean_delta": float(np.mean(v)), "ci95": [float(lo), float(hi)], "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    return {"reference": ref, "resamples": n, "vs_reference": res}
