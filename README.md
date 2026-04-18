# Customer Lifetime Value & Churn Prediction — SaaS

> **Who will leave, when, and how much revenue walks with them?** Three questions most SaaS dashboards can't answer. This project does — with a survival model for *when*, a BG/NBD + Gamma-Gamma model for *how much*, and an XGBoost classifier for *who*.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project matters
- Churn retention is **5–25× cheaper** than acquisition (Harvard Business Review).
- Yet most teams treat churn as a binary classification problem — losing the *time* and *value* dimensions.
- Here we model the full joint distribution: **P(churn)**, **E[time-to-churn]**, and **E[remaining revenue | alive]**.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — survival analysis + BG/NBD + Gamma-Gamma](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data Card](./data/data_card.md)
- [Notebook outlines](./notebooks/)
- [FastAPI service](./api/main.py)
- [Next.js UI](./ui/app/page.tsx)
- [Medium](./content/medium_article.md) · [LinkedIn](./content/linkedin_story.md) · [YouTube](./content/youtube_transcript.md) · [Hashtags](./content/hashtags.md)

## Headline results (target)

| Metric | Baseline (logistic) | Our ensemble | Target improvement |
|--------|---------------------|--------------|--------------------|
| PR-AUC (churn@90d) | 0.31 | **0.52** | +21 pts |
| C-index (time-to-churn) | 0.58 | **0.74** | +16 pts |
| CLV MAPE (12-month) | 38% | **19%** | -19 pts |

## Quickstart
```bash
pip install -e ".[dev]"
jupyter lab notebooks/              # walk through EDA → model → eval
uvicorn api.main:app --reload       # serve predictions on :8000
cd ui && npm install && npm run dev # demo dashboard on :3000
```

## Stack
Python · pandas · scikit-learn · XGBoost · **lifelines** (Cox PH) · **lifetimes** (BG/NBD + Gamma-Gamma) · SHAP · MLflow · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · [Medium](#) · [LinkedIn](#) · [GitHub](#)
