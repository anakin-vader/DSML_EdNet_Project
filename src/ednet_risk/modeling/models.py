"""Model pipelines. Every learned preprocessing step (skew detection, imputation, scaling) is a pipeline step, so it is
fit on the training rows only and merely applied to validation/test."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("logreg", "random_forest", "hist_gb")


class LogSkewed(BaseEstimator, TransformerMixin):
    """log1p on non-negative columns whose skewness on the TRAINING data exceeds `threshold`."""

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        nonneg = X.min(axis=0) >= 0
        sk = np.where(nonneg, skew(X, axis=0, nan_policy="omit"), 0.0)
        self.columns_ = np.flatnonzero(nonneg & (np.nan_to_num(sk) > self.threshold))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        X[:, self.columns_] = np.log1p(np.clip(X[:, self.columns_], 0, None))
        return X


def make_pipeline(name: str, params: dict, seed: int, skew_threshold: float = 2.0) -> Pipeline:
    imp = ("impute", SimpleImputer(strategy="median"))
    if name == "logreg":
        return Pipeline([("log", LogSkewed(skew_threshold)), imp, ("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=params["C"], max_iter=2000, random_state=seed))])
    if name == "random_forest":
        return Pipeline([imp, ("clf", RandomForestClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
            n_jobs=-1, random_state=seed))])
    if name == "hist_gb":
        return Pipeline([imp, ("clf", HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
            l2_regularization=params["l2_regularization"], max_iter=params["max_iter"], early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=params["n_iter_no_change"], random_state=seed))])
    raise ValueError(name)


def expand_grid(name: str, spec: dict) -> list[dict]:
    """Cartesian product of the list-valued entries; scalars are carried into every candidate."""
    keys = [k for k, v in spec.items() if isinstance(v, list)]
    fixed = {k: v for k, v in spec.items() if not isinstance(v, list)}
    return [{**fixed, **dict(zip(keys, combo))} for combo in itertools.product(*(spec[k] for k in keys))]
