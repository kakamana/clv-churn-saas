"""FastAPI service for CLV & Churn.

Run:
    uvicorn api.main:app --reload

Endpoints:
    GET  /health            - liveness
    POST /predict           - single-account prediction
    POST /predict/batch     - batch prediction (up to 1000 accounts)
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="CLV & Churn - SaaS", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Account(BaseModel):
    account_id: str
    plan_tier: Literal["starter", "pro", "enterprise"]
    seats: int = Field(ge=1)
    mrr: float = Field(ge=0)
    seats_active_ratio: float = Field(ge=0, le=1)
    feature_adoption: float = Field(ge=0, le=1)
    days_since_last_login: int = Field(ge=0)
    support_tickets: int = Field(ge=0)
    payment_failures_90d: int = Field(ge=0)
    signup_age_months: int = Field(ge=0)
    contract_months_remaining: int = Field(ge=0)
    industry: str
    country: str
    signup_channel: Literal["organic", "paid", "partner", "outbound"]
    frequency: int | None = None
    recency: float | None = None
    T: float | None = None
    monetary_value: float | None = None


class Prediction(BaseModel):
    account_id: str
    churn_probability_90d: float
    expected_days_to_churn: float
    clv_12m: float
    top_risk_factors: list[str] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(account: Account) -> Prediction:
    try:
        # from src.clv_churn.serve import predict_account
        # result = predict_account(account.model_dump())
        # Stub until artifacts are trained; replace with the call above.
        result = dict(
            churn_probability_90d=0.18,
            expected_days_to_churn=210.0,
            clv_12m=account.mrr * 12 * 0.82,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))

    return Prediction(
        account_id=account.account_id,
        top_risk_factors=["days_since_last_login", "feature_adoption", "payment_failures_90d"],
        **result,
    )


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(accounts: list[Account]) -> list[Prediction]:
    if len(accounts) > 1000:
        raise HTTPException(status_code=413, detail="Max 1000 accounts per batch")
    return [predict(a) for a in accounts]
