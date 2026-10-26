"""User-level train/val/test assignment, stratified on the label and nested across cohorts.

One row per user, so splitting rows is splitting users. The secondary cohort (all eligible users) contains the
primary one; primary users keep their split there and the remaining users are split independently, so no user can be in
train for one cohort and test for the other. Deterministic given the seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "test")


def _split_ids(ids: np.ndarray, y: np.ndarray, fractions: dict, seed: int) -> dict[str, np.ndarray]:
    order = np.argsort(ids, kind="stable")           # input order must not matter
    ids, y = ids[order], y[order]
    train_f, val_f, test_f = (fractions[k] for k in SPLITS)
    tr, rest, _, y_rest = train_test_split(ids, y, train_size=train_f, stratify=y, random_state=seed)
    va, te = train_test_split(rest, train_size=val_f / (val_f + test_f), stratify=y_rest, random_state=seed)
    return {"train": tr, "val": va, "test": te}


def assign_splits(cohort: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """`cohort`: user_id, label, in_primary, in_secondary. Returns a split name per row (NaN outside the secondary cohort)."""
    assert cohort["user_id"].is_unique, "splits are per user: user_id must be unique"
    out = pd.Series(np.nan, index=cohort.index, dtype=object)
    sec = cohort[cohort["in_secondary"]]
    for mask in (sec["in_primary"], ~sec["in_primary"]):   # primary first; the rest independently
        part = sec[mask]
        for name, ids in _split_ids(part["user_id"].to_numpy(), part["label"].to_numpy(), fractions, seed).items():
            out[cohort["user_id"].isin(ids)] = name
    return out
