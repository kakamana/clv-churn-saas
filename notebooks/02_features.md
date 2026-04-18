# Notebook 02 — Feature Engineering

## 1. Temporal features
>>> For each account, compute 6-month rolling slope of `seats_active_ratio`, `feature_adoption`, and `mrr`.
>>> Save `features_panel.parquet`.

## 2. Stability checks
>>> Distribution of `usage_slope` in train vs validation months — PSI < 0.1 expected.

## 3. Target encoding with CV leakage guard
>>> Wrap `category_encoders.TargetEncoder` in a `StratifiedKFold` to avoid leakage on `industry`, `country`, `signup_channel`.

## 4. Survival-specific features
>>> Build duration + event columns for Cox model (right-censor at 365 days).

## 5. BG/NBD inputs
>>> Aggregate per account: `frequency` (count of renewal months), `recency` (months since last renewal), `T` (tenure), `monetary_value` (avg MRR).

## 6. Persist
>>> Save preprocessor pipeline (`build_feature_pipeline()`) and the engineered training frame.
