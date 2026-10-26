"""Read EdNet-KT4 user files straight from the ZIP (never extracted).

Listing uses only the zip central directory (no decompression), so it is cheap even for 298k entries.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import COLUMNS

_USER_RE = re.compile(r"^(?:.*/)?u(\d+)\.csv$")


def list_user_entries(zip_path: str | Path) -> list[tuple[int, str]]:
    """Sorted [(user_id, entry_name)] from the central directory only."""
    with zipfile.ZipFile(zip_path) as zf:
        entries = []
        for info in zf.infolist():
            m = _USER_RE.match(info.filename)
            if m and not info.is_dir():
                entries.append((int(m.group(1)), info.filename))
    entries.sort()
    return entries


def sample_entries(entries: list[tuple[int, str]], n: int, seed: int) -> list[tuple[int, str]]:
    """Reproducible simple random sample (sorted by user id). Depends only on the sorted id list, n and seed."""
    if n >= len(entries):
        return list(entries)
    idx = np.random.default_rng(seed).choice(len(entries), size=n, replace=False)
    return [entries[i] for i in sorted(idx)]


def read_user(zf: zipfile.ZipFile, name: str) -> tuple[pd.DataFrame | None, str | None]:
    """Return (frame of raw strings, issue). issue in {None, 'empty_file', 'header_mismatch', 'parse_error'}."""
    raw = zf.read(name)
    if not raw.strip():
        return None, "empty_file"
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
    except pd.errors.EmptyDataError:
        return None, "empty_file"
    except (pd.errors.ParserError, UnicodeDecodeError):
        return None, "parse_error"
    if list(df.columns) != COLUMNS:
        return None, "header_mismatch"
    return df, None
