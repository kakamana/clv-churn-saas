# Notebook 01 — EDA: FlowDesk Synthetic SaaS Churn

> Convert to `01_eda.ipynb`. Each `##` is a markdown cell; each bullet that starts with `>>>` is a code cell.

## 0. Setup
>>> `from clv_churn.data import generate_synthetic; panel = generate_synthetic(seed=42)`
>>> import pandas/numpy/seaborn/matplotlib; set style.

## 1. Data glossary
Summarize the 17 columns (copy from `data/data_card.md`).

## 2. Shape & quality
>>> `panel.info(); panel.describe(include='all')`
>>> Missingness heatmap (should be near-empty by construction).

## 3. Churn base rate over time
>>> Plot monthly churn rate by `snapshot_month`.
Expected: near-constant ~1.8%/mo with mild drift if `drift_scale>0`.

## 4. Plan-tier comparisons
>>> Histograms of `mrr`, `seats`, `feature_adoption` faceted by `plan_tier`.

## 5. Kaplan-Meier curves (the sanity plot)
>>> From `lifelines`, fit KMF per plan; overlay survival curves.
Takeaway: enterprise has the longest median survival; starter the shortest.

## 6. Correlation / association
>>> Numeric correlation matrix.
>>> Cramer's V between categorical features and `churned_next_90d`.

## 7. Feature-target bivariate
>>> Boxplots of top-4 numeric features by churn label.
>>> Crosstabs for `country` x churn; `industry` x churn.

## 8. Usage trend hypothesis
>>> Compute 6-month slope of `seats_active_ratio` per account; plot distribution by churn label.
Expected: churners have strongly negative slopes.

## 9. Modeling hypotheses to test (handoff to notebook 02)
1. Low + declining `seats_active_ratio` is the strongest leading indicator.
2. `payment_failures_90d` is a late, high-precision signal.
3. `days_since_last_login` monotonically raises hazard.
4. Enterprise tier has the lowest hazard at equal usage.
5. `feature_adoption` moderates the effect of tenure.

## 10. Conclusions for the Medium article
Capture 3 chart screenshots for the Results section.
