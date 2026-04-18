"""Feature engineering for CLV & Churn project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "seats",
    "mrr",
    "seats_active_ratio",
    "feature_adoption",
    "days_since_last_login",
    "support_tickets",
    "payment_failures_90d",
    "signup_age_months",
    "contract_months_remaining",
]
CATEGORICAL_FEATURES = ["plan_tier", "industry", "country", "signup_channel"]


class UsageTrendFeatures(BaseEstimator, TransformerMixin):
    """Compute rolling slope of seats_active_ratio per account.

    The panel is expected to have columns (account_id, snapshot_month,
    seats_active_ratio). For training-frame rows (one row per account at
    cutoff), the caller is responsible for joining the derived slope.
    """

    def __init__(self, window_months: int = 6) -> None:
        self.window_months = window_months

    def fit(self, X, y=None):
        return self

    def transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        g = panel.sort_values(["account_id", "snapshot_month"]).groupby("account_id")
        slope = g["seats_active_ratio"].apply(
            lambda s: _rolling_slope(s, self.window_months)
        )
        return panel.assign(usage_slope=slope.values)


def _rolling_slope(s: pd.Series, w: int) -> pd.Series:
    x = np.arange(w)

    def slope(window):
        if len(window) < w:
            return np.nan
        y = window.values
        return np.polyfit(x, y, 1)[0]

    return s.rolling(w).apply(slope, raw=False)


def build_feature_pipeline() -> Pipeline:
    """Preprocessing pipeline consumed by the XGBoost classifier."""
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("pre", pre)])
