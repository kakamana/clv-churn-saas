# Notebook 04 — Evaluation

## 1. Held-out test metrics
>>> Populate the table in `docs/04_evaluation.md`.

## 2. Calibration
>>> Reliability diagram + Brier decomposition.

## 3. SHAP
>>> Global bar + beeswarm for XGBoost.
>>> Waterfall on 10 flagged accounts (sample: 5 true positives, 5 false positives).

## 4. Cox coefficients
>>> Forest plot of beta with 95% CI.

## 5. Business impact
>>> Sort test accounts by predicted risk; compute expected retained ARR under save-offer assumptions (see BRD §4).

## 6. Robustness
>>> Regenerate test data with `drift_scale=0.1`; measure PR-AUC decay.

## 7. Conclusions
>>> Draft the "Results" paragraph for the Medium article.
