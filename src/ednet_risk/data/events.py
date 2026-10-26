"""Compact per-event representation used by every downstream step (cache -> pilot -> features)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ACTIONS, ITEM_PREFIXES, PLATFORMS, SOURCES, encode

EVENT_COLUMNS = ["user_id", "ts", "action", "source", "platform", "item_prefix", "item_num"]


def compact_events(user_id: int, df: pd.DataFrame) -> pd.DataFrame:
    """Raw string frame -> typed, timestamp-sorted frame. Rows with unparseable timestamps are dropped."""
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    keep = ts.notna().to_numpy()
    df, ts = df.loc[keep], ts[keep]
    item = df["item_id"]
    out = pd.DataFrame({
        "user_id": np.full(len(df), user_id, dtype=np.int32),
        "ts": ts.to_numpy(dtype=np.int64),
        "action": encode(df["action_type"], ACTIONS),
        "source": encode(df["source"], SOURCES),
        "platform": encode(df["platform"], PLATFORMS),
        "item_prefix": encode(item.str[:1], ITEM_PREFIXES),
        "item_num": pd.to_numeric(item.str[1:], errors="coerce").fillna(-1).astype(np.int32).to_numpy(),
    })
    # stable sort keeps original order for equal timestamps
    return out.sort_values("ts", kind="stable", ignore_index=True)
