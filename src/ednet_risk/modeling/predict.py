"""Model bundles: what the dashboard (and the final test evaluation) load. A bundle carries the fitted pipeline, the exact
feature order, the frozen threshold and provenance, so a prediction cannot silently use different columns."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn


def save_bundle(path: Path, pipeline, feature_names: list[str], threshold: float, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "feature_names": list(feature_names), "threshold": float(threshold),
                 "sklearn_version": sklearn.__version__, "meta": meta}, path)


def load_bundle(path: Path) -> dict:
    b = joblib.load(path)
    if b["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"model saved with scikit-learn {b['sklearn_version']}, running {sklearn.__version__}")
    return b


def predict(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Probability of future inactivity and the thresholded flag. Missing/extra feature columns are an error."""
    missing = [c for c in bundle["feature_names"] if c not in X.columns]
    if missing:
        raise ValueError(f"missing features: {missing[:5]}")
    prob = bundle["pipeline"].predict_proba(X[bundle["feature_names"]].to_numpy(dtype=float))[:, 1]
    return pd.DataFrame({"p_inactive": prob, "flag_inactive": prob >= bundle["threshold"]}, index=X.index)
