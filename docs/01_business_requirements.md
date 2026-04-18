# Business Requirements — CLV & Churn Prediction for SaaS

## 1. Problem Statement
**FlowDesk** (synthetic SaaS company, B2B workflow automation, 42k paying accounts) loses roughly 1.8% of its accounts each month. The Customer Success team only flags at-risk customers *after* a support ticket or a usage cliff — typically within 14 days of the customer silently deciding to leave. By that point, win-back success is ~12%. Leadership wants a **60-day early warning system** that ranks accounts by churn risk *and* quantifies the revenue at stake, so Customer Success can triage retention plays by expected value, not gut feel.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| VP Customer Success | Reduce net revenue churn | Retained ARR per CSM up 25% |
| Head of Growth | Fund retention vs acquisition efficiently | Unified CAC:LTV dashboard |
| CFO | Forecast-able revenue | 12-month revenue forecast MAPE < 20% |
| Data Science Lead | Repeatable production pipeline | Automated weekly re-training, CI gated |
| Account Executive | Prioritized outreach list | Daily feed of top-100 at-risk accounts |

## 3. Business Objectives
1. Flag **60% of accounts that churn in the next 90 days within the top 20%** of predicted risk by end of Q1.
2. Produce a **12-month revenue forecast** per account with MAPE under 20%.
3. Give CSMs an explainable "why this account is at risk" view (SHAP top-5) for every flagged account.
4. Deploy a FastAPI service hitting **p95 < 150 ms** for a single-account prediction.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Recall @ top-20% (90-day churn) | Share of actual 90-day churners inside the top 20% of predicted risk | ≥ 60% | 40% (heuristic tenure+usage) |
| PR-AUC | Area under precision-recall curve | ≥ 0.50 | 0.31 |
| C-index (time-to-churn) | Concordance of predicted survival vs observed | ≥ 0.72 | 0.58 |
| 12-mo CLV MAPE | Mean abs % error on 12-mo forward revenue per account | ≤ 20% | 38% |
| Business lift | Expected retained ARR from top-100 weekly actions | ≥ $250k / quarter | – |

## 5. Scope
**In scope**
- Paid B2B accounts only
- Features: product usage, billing, support, contract, firmographics
- Output: churn probability + expected time-to-churn + expected 12-mo revenue

**Out of scope**
- Free-tier or trial accounts (different funnel, separate model)
- Causal uplift (who *responds* to a save offer) — deferred to project #48
- Real-time sub-second inference (batch + on-demand is enough)

## 6. Constraints & Assumptions
- All data anonymized; no PII in model features.
- Training data covers 36 months; models use only last 24 to avoid regime shift.
- Must run within a single 16-GB-RAM pod — no GPU required.
- GDPR: right-to-explanation → SHAP explanations per decision are mandatory.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Label leakage via cancellation-day features | High | High | Strict temporal cutoff at prediction date; feature audit checklist |
| Concept drift (pricing changes, new plans) | Medium | High | Weekly PSI on top features; auto-retrain trigger |
| Survivor bias (only "alive" accounts in training) | Medium | Medium | Right-censoring in Cox model; inverse-probability weights |
| Over-alerting fatigue in CSM team | Medium | Medium | Calibrated probabilities + budget constraint on top-K |

## 8. Timeline
- **Week 1** — Data contract, synthetic data generator, EDA notebook
- **Week 2** — Baseline logistic + Cox PH; MLflow tracking live
- **Week 3** — XGBoost + BG/NBD ensemble; SHAP explanations
- **Week 4** — FastAPI + Next.js demo; Docker build
- **Week 5** — Drift monitoring, CI, content (Medium / LinkedIn / YouTube)
