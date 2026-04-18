"""Model training / persistence for CLV & Churn."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .features import build_feature_pipeline

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(exist_ok=True, parents=True)


def train_churn_classifier(
    df: pd.DataFrame,
    y: pd.Series,
    xgb_params: dict | None = None,
) -> Pipeline:
    """Fit an isotonic-calibrated XGBoost on the training frame."""
    xgb_params = xgb_params or dict(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.2,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
    )
    pipe = Pipeline(
        steps=[
            ("preproc", build_feature_pipeline()),
            (
                "xgb",
                CalibratedClassifierCV(
                    estimator=XGBClassifier(**xgb_params),
                    method="isotonic",
                    cv=5,
                ),
            ),
        ]
    )
    pipe.fit(df, y)
    return pipe


def train_cox_ph(df: pd.DataFrame):
    """Fit a Cox PH model on the training frame. Requires `lifelines`."""
    from lifelines import CoxPHFitter

    horizon_days = 365
    duration = df["time_to_churn_days"].fillna(horizon_days).clip(upper=horizon_days)
    event = df["time_to_churn_days"].notna().astype(int)

    train = df[[
        "mrr", "seats", "seats_active_ratio", "feature_adoption",
        "days_since_last_login", "support_tickets",
        "payment_failures_90d", "signup_age_months",
    ]].copy()
    train["duration"] = duration.values
    train["event"] = event.values

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(train, duration_col="duration", event_col="event")
    return cph


def train_bgnbd_gamma_gamma(df: pd.DataFrame):
    """Fit BG/NBD + Gamma-Gamma over the account-month panel.

    Requires `lifetimes`. Inputs are expected to be one row per account
    with the 'recency' (t_x), 'T' (tenure), 'frequency' (# repeat renewals),
    and 'monetary_value' (average revenue per renewal) columns.
    """
    from lifetimes import BetaGeoFitter, GammaGammaFitter

    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(df["frequency"], df["recency"], df["T"])

    paid = df[df["frequency"] > 0]
    ggf = GammaGammaFitter(penalizer_coef=0.001)
    ggf.fit(paid["frequency"], paid["monetary_value"])
    return bgf, ggf


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)
