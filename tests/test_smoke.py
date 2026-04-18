from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_stub():
    payload = dict(
        account_id="A1",
        plan_tier="pro",
        seats=10,
        mrr=200,
        seats_active_ratio=0.5,
        feature_adoption=0.3,
        days_since_last_login=7,
        support_tickets=2,
        payment_failures_90d=0,
        signup_age_months=10,
        contract_months_remaining=0,
        industry="tech",
        country="US",
        signup_channel="paid",
    )
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability_90d"] <= 1
    assert body["clv_12m"] >= 0


def test_synthetic_data_generator_deterministic():
    from clv_churn.data import generate_synthetic

    a = generate_synthetic(n_accounts=200, n_months=3, seed=7)
    b = generate_synthetic(n_accounts=200, n_months=3, seed=7)
    assert (a.reset_index(drop=True) == b.reset_index(drop=True)).all().all()
