# CLAUDE.md — Customer Lifetime Value & Churn (SaaS)

> Drop-in context for resuming a Claude Code session in this folder.

## Resume prompt (paste into Claude)

```
I'm continuing work on my CLV & Churn SaaS project — a three-model ensemble
(XGBoost + Cox PH + BG/NBD + Gamma-Gamma) on a synthetic 42k-account panel.

Context:
- I'm Asad, MADS @ U-Michigan; day job in Dubai HR.
- This project is #1 in 01_classical_ml. See ../../projectlist.txt for the full portfolio.
- Content under content/ is private (gitignored); don't publish/reference externally.
- Data: synthetic generator at src/clv_churn/data.py (deterministic, seeded).

Please read in order:
1. README.md
2. docs/01_business_requirements.md (FlowDesk problem, KPIs)
3. docs/02_feasibility_study.md (why synthetic, cost model)
4. docs/03_methodology.md (XGBoost + Cox + BG/NBD math)
5. docs/04_evaluation.md (metric targets, business-impact sim)
6. src/clv_churn/{data,features,models,serve}.py (implementation)
7. api/main.py + ui/app/page.tsx (serving layer)

What I'd typically work on next:
- Run the synthetic generator end-to-end and wire up notebooks 01–04
- Train the three models and save artifacts to models/
- Replace the stub response in api/main.py with serve.predict_account(...)
- SHAP explanation output in the API response
- Drift monitor in mlops/

Tell me: given the current state, what's the smallest next unit of work?
```

## Skills / subagents to use

- **Explore** — to survey `src/` and `notebooks/` changes between sessions.
- **Plan** — when touching the model training loop or API contract.
- **general-purpose** — multi-step execution once a plan is agreed.

## Tools commonly used
- `Read`, `Grep`, `Glob` for investigation
- `Edit` for incremental changes (prefer over `Write` on existing files)
- `Bash` for `pip install -e ".[dev]"`, `uvicorn`, `pytest`, `npm run dev`
- `TaskCreate` / `TaskUpdate` for multi-step work

## Key commands

```bash
pip install -e ".[dev]"                 # dependencies
python -m clv_churn.data                # regenerate synthetic data
jupyter lab notebooks/                  # EDA → model → eval
uvicorn api.main:app --reload           # API on :8000
cd ui && npm install && npm run dev     # UI on :3000
pytest -q                               # tests
ruff check .                            # lint
```

## Artifacts (gitignored)
- `data/raw/flowdesk.parquet` — synthetic panel
- `models/churn_clf.pkl`, `cox_ph.pkl`, `bgf.pkl`, `ggf.pkl`
- `mlruns/` — MLflow tracking

## Publishing checklist
- [ ] Notebooks 01–04 runnable end-to-end
- [ ] Models trained, artifacts in `models/`
- [ ] API returns real predictions (stub replaced)
- [ ] UI shows live values from API
- [ ] `mlops/model_card.md` filled with held-out metrics
- [ ] `content/` drafted (private): Medium, LinkedIn, YouTube 15–20 min, hashtags, image prompts
- [ ] New GitHub repo created; push with `git remote add origin … && git push -u origin main`
- [ ] Medium / LinkedIn / YouTube published; links added to README top
