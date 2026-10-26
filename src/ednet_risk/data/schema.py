"""EdNet-KT4 schema and categorical vocabularies.

Codes: 0 = missing, -1 = value not in vocabulary (counted by verification so the vocab can be extended).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["timestamp", "action_type", "item_id", "cursor_time", "source", "user_answer", "platform"]

ACTIONS = ["enter", "respond", "submit", "erase_choice", "undo_erase_choice", "play_audio", "pause_audio",
           "play_video", "pause_video", "pay", "refund", "enroll_coupon", "quit"]  # 'quit' found by sample verification
SOURCES = ["diagnosis", "sprint", "my_note", "archive", "review_quiz", "tutor", "adaptive_offer", "review"]
PLATFORMS = ["mobile", "web"]
ITEM_PREFIXES = ["b", "q", "l", "e", "p", "u", "t"]  # bundle, question, lecture, explanation, payment, ...

MS_PER_DAY = 86_400_000
# Documented KT2-KT4 start: "since Aug. 27, 2018" (timestamps are shifted by the authors; see CLAUDE.md).
KT4_DOCUMENTED_START_MS = int(pd.Timestamp("2018-08-27", tz="UTC").timestamp() * 1000)

VOCABS = {"action": ACTIONS, "source": SOURCES, "platform": PLATFORMS, "item_prefix": ITEM_PREFIXES}


def encode(series: pd.Series, vocab: list[str]) -> np.ndarray:
    """Map strings to int8 codes (1..len(vocab)); missing -> 0; unseen -> -1."""
    mapping = {v: i + 1 for i, v in enumerate(vocab)}
    codes = series.map(mapping)
    out = codes.fillna(-1).astype(np.int8).to_numpy().copy()
    out[series.isna().to_numpy()] = 0
    return out
