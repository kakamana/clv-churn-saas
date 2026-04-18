# Notebook 03 — Modeling

## 1. Temporal split
- Train: months 1-18 · Val: 19-21 · Test: 22-24.

## 2. Baseline
>>> Logistic regression on raw features. Log PR-AUC, Recall@20% to MLflow.

## 3. XGBoost with isotonic calibration
>>> `train_churn_classifier(...)` from `src/clv_churn/models.py`.
>>> Optuna TPE, 50 trials, objective = val PR-AUC.

## 4. Cox PH
>>> `train_cox_ph(...)`. Print coefficient table with 95% CIs.
>>> Schoenfeld residual test for proportional-hazards assumption.

## 5. BG/NBD + Gamma-Gamma
>>> `train_bgnbd_gamma_gamma(...)`. Plot actual vs predicted transactions.

## 6. Ensemble scoring
>>> For each account:
>>> - `p_churn_90d` from XGBoost (calibrated)
>>> - `expected_days_to_churn` from Cox survival integral
>>> - `clv_12m` from BG/NBD x Gamma-Gamma

## 7. Persist
>>> Save `churn_clf.pkl`, `cox_ph.pkl`, `bgf.pkl`, `ggf.pkl` to `models/`.
