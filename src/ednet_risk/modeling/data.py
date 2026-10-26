"""Load the primary-cohort model table. The held-out test split is unreachable unless `allow_test=True` is passed,
which only the one-time final evaluation may do."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import data_dir

# Label inputs and bookkeeping that must never be model features.
FORBIDDEN_FEATURES = {"label", "n_future", "n_after", "anchor_ts", "first_ts", "censored", "split", "in_primary",
                      "in_secondary", "n_window", "active_days_window"}


def load_primary(splits: tuple[str, ...], features_dir: Path | None = None, allow_test: bool = False
                 ) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for the primary cohort restricted to `splits`; X is indexed by user_id, columns = feature order."""
    if "test" in splits and not allow_test:
        raise PermissionError("the test split is reserved for the one-time final evaluation (allow_test=True)")
    d = features_dir or data_dir() / "features"
    cohort = pd.read_parquet(d / "cohort.parquet", columns=["user_id", "label", "in_primary", "split"])
    pos = (cohort["in_primary"] & cohort["split"].isin(splits)).to_numpy().nonzero()[0]
    feats = pd.read_parquet(d / "features.parquet")
    sel_c, sel_f = cohort.iloc[pos], feats.iloc[pos]          # rows of other splits are dropped here and never used
    assert (sel_c["user_id"].to_numpy() == sel_f["user_id"].to_numpy()).all(), "feature/cohort rows misaligned"
    assert not FORBIDDEN_FEATURES & set(sel_f.columns), "label input or bookkeeping column in the feature table"
    X = sel_f.set_index("user_id")
    y = sel_c.set_index("user_id")["label"].astype(int)
    assert X.index.is_unique and not X.isna().any().any()
    return X, y
