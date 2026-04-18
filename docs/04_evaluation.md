# Evaluation Plan — CLV & Churn

## 1. Held-out test set
Final evaluation runs on the **last 2 months** of the synthetic dataset (not seen during training or tuning).

## 2. Primary scorecard (to be filled once model runs)
| Model | PR-AUC | Recall@20% | C-index | CLV MAPE | Brier | ECE |
|-------|--------|-----------|---------|----------|-------|-----|
| Logistic (baseline) | – | – | n/a | n/a | – | – |
| Cox PH | n/a | – | – | n/a | – | – |
| XGBoost + isotonic | – | – | n/a | n/a | – | – |
| BG/NBD + Gamma-Gamma | n/a | n/a | n/a | – | n/a | n/a |
| **Ensemble** | – | – | – | – | – | – |

## 3. Calibration
- Reliability diagram (10 deciles) for XGBoost before & after isotonic.
- Brier score decomposition into reliability + resolution + uncertainty.

## 4. Slice analysis
Performance by slice — flag disparities > 5 pts.
- `plan_tier` ∈ {starter, pro, enterprise}
- `country` (top 8 + "other")
- `industry`
- `tenure_bucket` ∈ {0–3, 3–12, 12–24, 24+ months}

## 5. Error analysis
- Confusion matrix at the operating threshold (set by Recall@20% budget).
- 10 worst false positives + 10 worst false negatives → SHAP waterfalls in appendix.

## 6. Robustness
- **Drift injection:** randomly shift `feature_adoption` by ±15% in test → measure PR-AUC decay.
- **Adversarial features:** drop top-1 feature → measure fallback performance.

## 7. Business impact simulation
- Sort test accounts by predicted risk.
- Assume top-100 weekly get a save offer; save rate 15%; average saved MRR = $780.
- Expected quarterly retained ARR = 100 × 12 weeks × 0.15 × $780 = **$140k per quarter**, before uplift corrections.

## 8. Deployment readiness checklist
- [ ] Ensemble beats logistic baseline by ≥ 20 PR-AUC points
- [ ] C-index ≥ 0.72
- [ ] CLV MAPE ≤ 20%
- [ ] No slice is > 5 pts below overall recall
- [ ] p95 latency < 150 ms on single CPU
- [ ] Drift monitor live in MLflow dashboard
- [ ] SHAP explanations returned by `/predict`
- [ ] Model card drafted (`mlops/model_card.md`)
