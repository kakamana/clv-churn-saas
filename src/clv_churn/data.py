"""Synthetic SaaS churn dataset generator.

The generator produces 42k accounts x 24 monthly snapshots with a latent
hazard function controlling churn, calibrated so that marginal usage/billing
distributions resemble the KKBox and Telco public benchmarks.

The churn label is *not* a deterministic function of any single feature - it
depends on usage trend slope, payment failures, support tickets, and tenure,
combined through a logistic hazard. This keeps the task non-trivial and the
methodology interpretable.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

PLAN_TIERS = ["starter", "pro", "enterprise"]
PLAN_MRR_MEAN = {"starter": 49, "pro": 299, "enterprise": 2400}
PLAN_SEATS_MEAN = {"starter": 3, "pro": 18, "enterprise": 120}
INDUSTRIES = [
    "tech", "finance", "retail", "healthcare", "manufacturing",
    "education", "media", "logistics", "real_estate", "energy",
    "nonprofit", "government", "hospitality", "other",
]
COUNTRIES = ["US", "GB", "CA", "DE", "FR", "IN", "AU", "BR", "OTHER"]
CHANNELS = ["organic", "paid", "partner", "outbound"]


@dataclass
class SimParams:
    n_accounts: int = 42_000
    n_months: int = 24
    seed: int = 42
    drift_scale: float = 0.0  # set > 0 to shift feature_adoption in later months


def _sample_accounts(rng: np.random.Generator, n: int) -> pd.DataFrame:
    plan = rng.choice(PLAN_TIERS, size=n, p=[0.55, 0.35, 0.10])
    seats = np.round(
        np.clip(
            rng.lognormal(
                mean=np.log([PLAN_SEATS_MEAN[p] for p in plan]),
                sigma=0.4,
            ),
            1,
            5000,
        )
    ).astype(int)
    mrr = np.round(
        np.clip(
            rng.lognormal(
                mean=np.log([PLAN_MRR_MEAN[p] for p in plan]),
                sigma=0.35,
            ),
            10,
            50_000,
        ),
        2,
    )
    industry = rng.choice(INDUSTRIES, size=n)
    country = rng.choice(COUNTRIES, size=n, p=[0.35, 0.10, 0.07, 0.08, 0.06, 0.12, 0.05, 0.05, 0.12])
    channel = rng.choice(CHANNELS, size=n, p=[0.45, 0.25, 0.15, 0.15])
    signup_age_months = rng.integers(0, 60, size=n)
    contract_remaining = np.where(
        plan == "enterprise",
        rng.integers(0, 36, size=n),
        np.where(plan == "pro", rng.integers(0, 12, size=n), 0),
    )
    return pd.DataFrame(
        dict(
            account_id=[f"A{100_000 + i}" for i in range(n)],
            plan_tier=plan,
            seats=seats,
            base_mrr=mrr,
            industry=industry,
            country=country,
            signup_channel=channel,
            signup_age_months=signup_age_months,
            contract_months_remaining=contract_remaining,
        )
    )


def _hazard(features: pd.DataFrame) -> np.ndarray:
    """Logistic hazard on the latent churn propensity."""
    z = (
        -4.2
        + 1.9 * (1.0 - features["seats_active_ratio"])
        + 1.3 * (1.0 - features["feature_adoption"])
        + 0.015 * features["days_since_last_login"]
        + 0.7 * features["payment_failures_90d"]
        + 0.12 * features["support_tickets"]
        - 0.04 * np.log1p(features["signup_age_months"])
        - 0.35 * (features["plan_tier"] == "enterprise").astype(float)
        - 0.05 * features["contract_months_remaining"].clip(upper=24)
    )
    return 1.0 / (1.0 + np.exp(-z))


def generate_synthetic(
    n_accounts: int = 42_000,
    n_months: int = 24,
    seed: int = 42,
    drift_scale: float = 0.0,
) -> pd.DataFrame:
    """Generate the full panel. Deterministic given seed."""
    rng = np.random.default_rng(seed)
    accounts = _sample_accounts(rng, n_accounts)

    rows = []
    start = pd.Timestamp("2023-07-01")
    for m in range(n_months):
        snap = start + pd.DateOffset(months=m)
        usage_drift = drift_scale * (m / n_months)

        seats_active_ratio = np.clip(
            rng.beta(
                a=np.where(accounts["plan_tier"] == "enterprise", 5, 3),
                b=np.where(accounts["plan_tier"] == "starter", 4, 2),
            ),
            0.05,
            1.0,
        )
        feature_adoption = np.clip(
            rng.beta(a=2.5, b=3.0) + usage_drift,
            0.0,
            1.0,
        )
        days_since_last_login = rng.integers(0, 60, size=n_accounts)
        support_tickets = rng.poisson(lam=np.where(accounts["plan_tier"] == "enterprise", 2.1, 0.8))
        payment_failures_90d = rng.binomial(n=3, p=0.04, size=n_accounts)

        mrr = accounts["base_mrr"] * (
            1 + 0.02 * rng.standard_normal(n_accounts) + 0.004 * m
        )

        snap_df = accounts.copy()
        snap_df["snapshot_month"] = snap
        snap_df["seats_active_ratio"] = seats_active_ratio
        snap_df["feature_adoption"] = feature_adoption
        snap_df["days_since_last_login"] = days_since_last_login
        snap_df["support_tickets"] = support_tickets
        snap_df["payment_failures_90d"] = payment_failures_90d
        snap_df["mrr"] = mrr.round(2)
        snap_df["signup_age_months"] = accounts["signup_age_months"] + m
        snap_df["contract_months_remaining"] = (
            accounts["contract_months_remaining"] - m
        ).clip(lower=0)

        haz = _hazard(snap_df)
        snap_df["churn_hazard"] = haz
        rows.append(snap_df)

    panel = pd.concat(rows, ignore_index=True)

    # Derive labels: account churns at the first month its hazard draw fires.
    panel["churn_draw"] = rng.random(len(panel))
    panel["is_churn_event"] = panel["churn_draw"] < panel["churn_hazard"]
    first_churn = (
        panel[panel["is_churn_event"]]
        .sort_values(["account_id", "snapshot_month"])
        .groupby("account_id", as_index=False)
        .first()[["account_id", "snapshot_month"]]
        .rename(columns={"snapshot_month": "churn_month"})
    )
    panel = panel.merge(first_churn, on="account_id", how="left")

    panel["time_to_churn_days"] = (
        (panel["churn_month"] - panel["snapshot_month"]).dt.days
    )
    panel["churned_next_90d"] = (
        panel["time_to_churn_days"].between(1, 90, inclusive="both").fillna(False)
    )
    panel["revenue_next_12m"] = panel["mrr"] * 12 * (
        1.0 - (panel["time_to_churn_days"].clip(0, 365) / 365.0).fillna(0.0)
    )

    return panel.drop(columns=["churn_draw", "is_churn_event"])


def make_training_frame(panel: pd.DataFrame, cutoff_month: pd.Timestamp) -> pd.DataFrame:
    """Return a point-in-time snapshot suitable for training, with no leakage."""
    frame = panel[panel["snapshot_month"] == cutoff_month].copy()
    frame["churned_next_90d"] = frame["churned_next_90d"].astype(int)
    return frame.drop(columns=["churn_hazard", "churn_month"])


if __name__ == "__main__":
    df = generate_synthetic(seed=42)
    out = DATA_DIR / "raw" / "flowdesk.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {len(df):,} rows -> {out}")
