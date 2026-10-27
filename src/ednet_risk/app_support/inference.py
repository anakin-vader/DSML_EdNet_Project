"""Real inference for one student from an EdNet-KT4 activity CSV, reusing the training code path:
`compact_events` -> `dedup_events` -> `window_table(..., exclude payment events)` -> the frozen 68 features in the frozen order
-> the frozen model bundles (hash-checked against reports/phase4_validation/frozen_final.json).

Uploaded data is processed in memory only; nothing here writes it anywhere.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..data.events import compact_events
from ..data.schema import ACTIONS, COLUMNS, MS_PER_DAY, PLATFORMS, SOURCES
from ..features.behavior import PAYMENT_ACTIONS, window_table
from ..features.cohort import dedup_events
from ..modeling.predict import load_bundle, predict

MAX_BYTES = 25 * 1024 * 1024
MAX_ROWS = 600_000
MODEL_ORDER = ("hist_gb", "random_forest", "logreg")
PAYMENT_CODES = tuple(ACTIONS.index(a) + 1 for a in PAYMENT_ACTIONS)
_ITEM_RE = re.compile(r"^[a-z]\d+$")
EPOCH_MS_RANGE = (946_684_800_000, 2_000_000_000_000)     # 2000-01-01 .. 2033: guards against seconds / dates


class ModelsUnavailable(RuntimeError):
    pass


@dataclass
class Upload:
    df: pd.DataFrame | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Prepared:
    features: pd.DataFrame                  # 1 x 68, frozen order
    eligible: bool
    reasons: list[str]
    indicators: dict
    daily_events: list[int]                 # events per day index 0..K inside the window (payments excluded)
    warnings: list[str] = field(default_factory=list)


def read_upload(data: bytes) -> Upload:
    """Parse and validate raw bytes as one student's EdNet-KT4 CSV. Errors block prediction; warnings do not."""
    errors: list[str] = []
    warns: list[str] = []
    if not data or not data.strip():
        return Upload(None, ["The file is empty."])
    if len(data) > MAX_BYTES:
        return Upload(None, [f"The file is larger than {MAX_BYTES // 2**20} MB; a single student's file should be far smaller."])
    try:
        # utf-8-sig: spreadsheet exports start with a BOM that would otherwise corrupt the first header name
        df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:      # UnicodeDecodeError is a ValueError
        return Upload(None, [f"Could not read the file as CSV ({type(e).__name__})."])
    if list(df.columns) != COLUMNS:
        missing, extra = [c for c in COLUMNS if c not in df.columns], [c for c in df.columns if c not in COLUMNS]
        msg = "Header must be exactly: " + ", ".join(COLUMNS) + "."
        if missing:
            msg += f" Missing: {', '.join(missing)}."
        if extra:
            msg += f" Unexpected: {', '.join(map(str, extra))}."
        return Upload(None, [msg])
    if len(df) == 0:
        return Upload(None, ["The file has a header but no events."])
    if len(df) > MAX_ROWS:
        return Upload(None, [f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,} for one student."])

    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    bad_ts = int(ts.isna().sum())
    if bad_ts:
        errors.append(f"{bad_ts:,} row(s) have a non-numeric or missing timestamp (expected epoch milliseconds).")
    else:
        lo, hi = EPOCH_MS_RANGE
        out = int(((ts < lo) | (ts > hi)).sum())
        if out:
            errors.append(f"{out:,} timestamp(s) are outside the plausible epoch-millisecond range "
                          f"(e.g. seconds or formatted dates instead of milliseconds).")
    act_bad = sorted(set(df["action_type"].dropna()) - set(ACTIONS))
    if df["action_type"].isna().any():
        errors.append(f"{int(df['action_type'].isna().sum()):,} row(s) have no action_type.")
    if act_bad:
        errors.append("Unknown action_type value(s): " + ", ".join(act_bad[:6]) + ". Allowed: " + ", ".join(ACTIONS) + ".")
    for col, vocab in (("source", SOURCES), ("platform", PLATFORMS)):
        bad = sorted(set(df[col].dropna()) - set(vocab))
        if bad:
            warns.append(f"Unrecognised {col} value(s) ({', '.join(bad[:5])}) are ignored by the {col} features.")
    items = df["item_id"]
    n_bad_item = int(items.isna().sum() + (~items.dropna().str.match(_ITEM_RE)).sum())
    if n_bad_item:
        warns.append(f"{n_bad_item:,} item_id value(s) are missing or not of the form like 'q123'; they count as unknown items.")
    if not ts.dropna().is_monotonic_increasing:
        warns.append("Rows are not in time order; they are sorted before features are computed (as in training).")
    return Upload(None if errors else df, errors, warns)


def prepare(df: pd.DataFrame, frozen: dict, window_complete: bool = True) -> Prepared:
    """Build the frozen 68 features for one student. Eligibility uses the training cohort rules (all event types counted)."""
    cfg = load_config()["target"]
    K, H, m, min_days = cfg["observation_days"], cfg["horizon_days"], cfg["min_events"], cfg["min_active_days"]
    ev, n_dup = dedup_events(compact_events(0, df))
    first = int(ev["ts"].min())
    rel = ev["ts"].to_numpy() - first
    in_win = rel <= int(K * MS_PER_DAY)
    pay_in_win = int((in_win & np.isin(ev["action"].to_numpy(), PAYMENT_CODES)).sum())
    after = int((~in_win).sum())
    n_window = int(in_win.sum())
    days = np.unique(rel[in_win] // MS_PER_DAY)
    reasons = []
    if n_window < m:
        reasons.append(f"Only {n_window} event(s) in the first {K} days; the model was trained on students with at least {m}.")
    if len(days) < min_days:
        reasons.append(f"Only {len(days)} active day(s) in the first {K} days; the model was trained on students with at least {min_days}.")
    if not window_complete:
        reasons.append(f"You did not confirm that the file contains the complete first {K} days of activity.")
    only_payments = n_window > 0 and pay_in_win == n_window
    if only_payments:
        reasons.append("All events in the window are payment events; there is no learning activity to score.")

    names = frozen["feature_names"]
    feats = None
    if not only_payments and n_window > 0:
        f72, labels = window_table(ev, K, H, 0, cfg["session_gap_minutes"], PAYMENT_CODES)
        absent = [c for c in names if c not in f72.columns]
        if absent:                                    # never substitute placeholders for a missing feature
            raise ValueError(f"the feature code no longer produces the frozen feature(s): {absent[:5]}")
        feats = f72[names].reset_index(drop=True)
        bad = [c for c in names if not np.isfinite(float(feats.iloc[0][c]))]
        if bad:
            reasons.append(f"Feature(s) could not be computed from this file ({', '.join(bad[:4])}); no prediction is made.")
            feats = None
    daily = [0] * (K + 1)
    learn = in_win & ~np.isin(ev["action"].to_numpy(), PAYMENT_CODES)
    for d in (rel[learn] // MS_PER_DAY).astype(int):
        daily[min(d, K)] += 1
    ind = {"first_event_utc": str(pd.Timestamp(first, unit="ms", tz="UTC")), "anchor_utc": str(pd.Timestamp(first + int(K * MS_PER_DAY), unit="ms", tz="UTC")),
           "events_in_window": n_window, "learning_events_in_window": int(learn.sum()), "payment_events_ignored": pay_in_win,
           "active_days": int(len(days)), "events_after_anchor_ignored": after, "exact_duplicates_dropped": int(n_dup)}
    if feats is not None:
        r = feats.iloc[0]
        ind.update(sessions=int(r["n_sessions"]), active_minutes=float(r["active_minutes"]), recency_days=float(r["recency_days"]),
                   events_last_24h=int(r["n_last24h"]), distinct_items=int(r["n_distinct_items"]),
                   longest_gap_between_sessions_hours=float(r["max_intersession_gap_hours"]),
                   first_session_minutes=float(r["first_session_minutes"]), events_per_active_day=float(r["events_per_active_day"]))
    warns = []
    if 0 < after:
        warns.append(f"{after:,} event(s) after the 7-day window were ignored (they are not available at prediction time).")
    return Prepared(feats, not reasons, reasons, ind, daily, warns)


def load_models(root=None) -> dict:
    """Load the three frozen payment-free bundles, verifying their SHA-256, feature order and threshold against frozen_final.json."""
    from ..pipeline.phase4_train import sha256
    base = root or PROJECT_ROOT
    frozen_path = base / "reports" / "phase4_validation" / "frozen_final.json"
    manifest_path = base / "models" / "final" / "manifest.json"
    if not frozen_path.exists():
        raise ModelsUnavailable("reports/phase4_validation/frozen_final.json is missing.")
    if not manifest_path.exists():
        raise ModelsUnavailable("models/final/ is missing. Model files are git-ignored: copy them from the machine that trained them "
                                "or re-run the training pipeline described in HANDOFF.md.")
    try:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        wanted = {n: manifest["bundles"][n] for n in MODEL_ORDER}
        for n in MODEL_ORDER:
            frozen["models"][n]["sha256"], frozen["models"][n]["threshold"]        # presence check
        frozen["feature_names"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ModelsUnavailable(f"The manifest or the frozen configuration is unreadable or incomplete ({type(e).__name__}: {e}).") from e
    bundles = {}
    for n in MODEL_ORDER:
        path = base / wanted[n]
        if not path.exists():
            raise ModelsUnavailable(f"{wanted[n]} is missing.")
        if sha256(path) != frozen["models"][n]["sha256"]:
            raise ModelsUnavailable(f"{wanted[n]} does not match the frozen hash; refusing to use it.")
        try:
            b = load_bundle(path)
            names, thr = b["feature_names"], float(b["threshold"])
            b["pipeline"].predict_proba
        except RuntimeError as e:
            raise ModelsUnavailable(str(e)) from e
        except Exception as e:                                 # unreadable or malformed pickle despite a matching hash
            raise ModelsUnavailable(f"{wanted[n]} could not be loaded ({type(e).__name__}).") from e
        if names != frozen["feature_names"]:
            raise ModelsUnavailable(f"{wanted[n]} was trained on a different feature list or order than the frozen configuration.")
        if abs(thr - float(frozen["models"][n]["threshold"])) > 1e-12:
            raise ModelsUnavailable(f"{wanted[n]} carries a decision threshold that differs from the frozen one.")
        bundles[n] = b
    return {"bundles": bundles, "frozen": frozen}


def predict_all(models: dict, features: pd.DataFrame) -> dict:
    out = {}
    for n in MODEL_ORDER:
        r = predict(models["bundles"][n], features).iloc[0]
        if not 0.0 <= float(r["p_inactive"]) <= 1.0:        # also false for NaN
            raise ValueError(f"{n} returned an invalid probability: {r['p_inactive']}")
        out[n] = {"p_inactive": float(r["p_inactive"]), "flag": bool(r["flag_inactive"]), "threshold": float(models["bundles"][n]["threshold"])}
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Synthetic demonstration input. NEVER a real student: the page badges it and the values are random draws.
SYNTHETIC_PROFILES = {
    "steady": ("Steady learner", [(0, 9), (0, 20), (1, 19), (2, 8), (3, 21), (5, 18), (6, 19)]),
    "fading": ("Fading learner", [(0, 10), (0, 21), (1, 20), (2, 9)]),
}


def synthetic_student(profile: str = "steady", seed: int = 11) -> pd.DataFrame:
    """A random, EdNet-KT4-format activity table (strings), generated from `profile`. For demonstration only."""
    rng = np.random.default_rng(seed)
    t0 = 1_565_000_000_000
    rows = []
    for day, hour in SYNTHETIC_PROFILES[profile][1]:
        t = t0 + day * MS_PER_DAY + hour * 3_600_000 + int(rng.integers(0, 1_800_000))
        bundle = f"b{int(rng.integers(1000, 9000))}"
        rows.append((t, "enter", bundle, None, "sprint", None, "mobile"))
        for _ in range(int(rng.integers(4, 12))):
            t += int(rng.integers(8_000, 70_000))
            q = f"q{int(rng.integers(100, 9000))}"
            rows.append((t, "enter", q, None, "sprint", None, "mobile"))
            t += int(rng.integers(5_000, 40_000))
            rows.append((t, "respond", q, None, "sprint", str(rng.choice(list("abcd"))), "mobile"))
            t += int(rng.integers(500, 4_000))
            rows.append((t, "submit", bundle, None, "sprint", None, "mobile"))
            if rng.random() < 0.3:
                t += int(rng.integers(2_000, 20_000))
                rows.append((t, "play_audio", f"e{int(rng.integers(100, 900))}", str(int(rng.integers(0, 60_000))), "sprint", None, "mobile"))
                t += int(rng.integers(2_000, 20_000))
                rows.append((t, "pause_audio", rows[-1][2], str(int(rng.integers(0, 60_000))), "sprint", None, "mobile"))
        t += int(rng.integers(1_000, 9_000))
        rows.append((t, "quit", bundle, None, "sprint", None, "mobile"))
    df = pd.DataFrame(rows, columns=COLUMNS).astype(object)
    df["timestamp"] = df["timestamp"].astype(str)
    return df
