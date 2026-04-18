# Data Sources — CLV & Churn (SaaS)

## Primary source for this project

| Source | What it provides | Why synthetic |
|--------|------------------|---------------|
| `src/clv_churn/data.py` | 42k B2B SaaS accounts × 24 monthly snapshots, latent-hazard churn label | Real SaaS panel data with 24 months of usage + billing + support is proprietary. A calibrated synthetic generator is deterministic, publishable under MIT, and supports controlled drift experiments. |

Marginal distributions are calibrated against two public references (for sanity only — no row-level reuse):

- **KKBox Churn Prediction** — https://www.kaggle.com/c/kkbox-churn-prediction-challenge
- **Telco Customer Churn** — https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Reproducing the data

```bash
python -m clv_churn.data                         # writes data/raw/flowdesk.parquet
# or parameterize:
python -c "from clv_churn.data import generate_synthetic; \
           generate_synthetic(n_accounts=10_000, n_months=18, seed=7) \
             .to_parquet('data/raw/flowdesk_small.parquet', index=False)"
```

Determinism is enforced by `tests/test_smoke.py::test_synthetic_data_generator_deterministic`.

## Related open sources (not used here, but useful for extensions)

- **BLS JOLTS** — https://www.bls.gov/jlt/ — could replace the firmographic churn rate assumption with real quits-rate benchmarks.
- **data.gov — Census Bureau Business Dynamics Statistics** — survival curves of small businesses by sector.

## License / attribution

Synthetic data: **MIT** (with the rest of this project).
If you fork, please cite `github.com/YOUR_HANDLE/clv-churn-saas` — it is the simplest attribution.
