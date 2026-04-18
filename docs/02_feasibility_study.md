# Feasibility Study — CLV & Churn for SaaS

## 1. Data Feasibility
- **Source:** synthetic dataset generated in `src/clv_churn/data.py` — 42k accounts × 24 monthly snapshots.
- **Schema:** `account_id, snapshot_month, plan_tier, seats, mrr, seats_active_ratio, feature_adoption, support_tickets, days_since_last_login, payment_failures, contract_months_remaining, industry, country, signup_channel, churned_next_90d, time_to_churn_days, revenue_next_12m`.
- **Quality:** enforced by Great Expectations suite in `mlops/` (no-nulls on id/mrr/plan, monotonically increasing snapshot, realistic distributions).
- **Public equivalent:** KKBox churn challenge + Telco churn (Kaggle) are good sanity references; synthetic mirrors their marginal distributions.
- **Licensing:** synthetic → MIT, no restrictions.

**Why synthetic?** Real SaaS churn data with 24 months of signal is proprietary. A carefully calibrated simulator lets me (a) publish the code, (b) inject controllable drift for robustness experiments, and (c) demonstrate survival + CLV math on the same dataset.

## 2. Technical Feasibility
- **Algorithmic shortlist**
  - *Churn classifier:* logistic (baseline), XGBoost (main), TabNet (stretch).
  - *Time-to-churn:* Cox PH (baseline), Random Survival Forest, DeepSurv (stretch).
  - *Value:* BG/NBD + Gamma-Gamma (baseline), quantile gradient boosting (main).
- **Compute:** single laptop / 1 CPU pod — training < 10 minutes. No GPU needed.
- **Serving:** single FastAPI container, scikit-learn + XGBoost + lifelines objects pickled (~20 MB).
- **Latency target (p95 < 150 ms):** easily hit with cached model and pre-computed account features.

## 3. Economic Feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (Fly.io / Railway / ECS) | ~$10 |
| MLflow tracking (self-hosted or Databricks CE) | $0 |
| Object storage for models + data | ~$2 |
| Monitoring (Grafana Cloud free tier) | $0 |
| **Total** | **~$12 / mo** |

**Expected business value** at FlowDesk scale:
- 1.8% monthly churn × $12M ARR = $216k ARR at risk per month.
- If we save 15% of flagged at-risk revenue → ~$390k ARR retained per quarter.
- ROI payback: < 1 day of retained ARR.

## 4. Operational Feasibility
- **Retraining:** weekly scheduled GitHub Action; re-fits if PSI on top-5 features > 0.2 or recall@20% drops > 5 pts.
- **Monitoring:** Evidently drift report + Prometheus counters on inference latency and prediction distribution.
- **Ownership:** one on-call DS; runbook in `mlops/runbook.md` (degraded-mode fallback = last-known-good model).

## 5. Ethical / Legal Feasibility
- **Bias:** check whether recall@20% differs by `country` and `industry`. Report disparity in `docs/04_evaluation.md`.
- **Explainability:** GDPR Art. 22 → each prediction ships with SHAP top-5 contributors via the API.
- **PII:** none used; features are anonymized and aggregated.

## 6. Recommendation
**Go.** Data generator is deterministic and auditable; techniques are well-established; infra budget is trivial; business value is clear. Primary risk is label leakage, managed with an explicit temporal-cutoff test in CI.
