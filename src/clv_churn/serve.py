"""Inference wrapper used by the FastAPI app."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import models


@lru_cache(maxsize=1)
def _load_artifacts():
    return dict(
        churn_clf=models.load("churn_clf.pkl"),
        cox=models.load("cox_ph.pkl"),
        bgf=models.load("bgf.pkl"),
        ggf=models.load("ggf.pkl"),
    )


def predict_account(account: dict) -> dict:
    art = _load_artifacts()
    X = pd.DataFrame([account])

    p_churn = float(art["churn_clf"].predict_proba(X)[:, 1][0])

    survival = art["cox"].predict_survival_function(X[[
        "mrr", "seats", "seats_active_ratio", "feature_adoption",
        "days_since_last_login", "support_tickets",
        "payment_failures_90d", "signup_age_months",
    ]]).iloc[:, 0]
    # Expected time to churn = ∫ S(t) dt (truncated at 365 days).
    expected_days = float(np.trapz(survival.values, survival.index))

    exp_tx = float(art["bgf"].conditional_expected_number_of_purchases_up_to_time(
        12, account.get("frequency", 1), account.get("recency", 6), account.get("T", 12)
    ))
    exp_m = float(art["ggf"].conditional_expected_average_profit(
        account.get("frequency", 1), account.get("monetary_value", account.get("mrr", 100))
    ))
    clv_12m = exp_tx * exp_m

    return dict(
        churn_probability_90d=p_churn,
        expected_days_to_churn=expected_days,
        clv_12m=clv_12m,
    )
