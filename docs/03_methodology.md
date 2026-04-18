# Methodology — CLV & Churn for SaaS

This document answers three questions, each with its own mathematical model:

1. **Who will churn?** — probabilistic classification (XGBoost, calibrated).
2. **When will they churn?** — survival analysis (Cox proportional hazards).
3. **How much revenue walks with them?** — BG/NBD + Gamma-Gamma value model.

---

## 1. EDA plan
- Marginal distributions of `mrr`, `seats`, `feature_adoption`, `days_since_last_login` by churn status.
- Time-on-book histograms faceted by `plan_tier` → motivates survival framing.
- Correlation matrix + Cramer's V for categorical.
- Kaplan–Meier survival curves by cohort / plan — the "sanity plot".

## 2. Feature engineering
- **Usage trend features:** slope of `seats_active_ratio` over last 8, 13, 26 weeks (captures *change*, not just level).
- **Billing hygiene:** count of `payment_failures` in last 90 days.
- **Support signal:** rolling count + sentiment proxy (ticket category encoding).
- **Tenure features:** months-on-book, contract months remaining.
- **Target-encoded:** `industry`, `country`, `signup_channel` with CV-safe wrapper.

## 3. Who will churn — XGBoost classifier

**Setup.** Let $y_i \in \{0,1\}$ = account $i$ churns in next 90 days. Features $x_i \in \mathbb{R}^d$ at the prediction cutoff.

**Objective.** Regularized logistic loss:

$$ \mathcal{L}(\theta) = \sum_{i=1}^N \ell(y_i, F(x_i)) + \sum_{k=1}^K \Omega(f_k), \quad \Omega(f) = \gamma T + \tfrac{1}{2}\lambda \|w\|^2 $$

where $\ell$ is binary cross-entropy, $F = \sum_k f_k$ is the additive tree ensemble, $T$ is the number of leaves, $w$ the leaf weights.

**Second-order expansion** (Chen & Guestrin, 2016). For iteration $t$:

$$ \mathcal{L}^{(t)} \approx \sum_i \left[ g_i f_t(x_i) + \tfrac{1}{2} h_i f_t(x_i)^2 \right] + \Omega(f_t), \quad g_i = \partial_{F} \ell,\ h_i = \partial^2_F \ell $$

The optimal leaf weight and the resulting gain for a split become:

$$ w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma $$

**Calibration.** Raw XGBoost scores are not probabilities. We fit **isotonic regression** on the validation set so that $P(\text{churn}) = \text{iso}(\hat y)$.

## 4. When will they churn — Cox Proportional Hazards

**Hazard.** For duration $T$ = months until churn:

$$ h(t | x) = h_0(t)\, \exp(\beta^\top x) $$

$h_0(t)$ is a non-parametric baseline hazard, $\beta$ are regression coefficients. The *proportional* assumption: hazard ratios between two accounts are constant in time.

**Likelihood (Cox partial likelihood).** Given event times $t_1 < t_2 < \dots$ and risk set $R(t_i)$,

$$ L(\beta) = \prod_{i : \delta_i=1} \frac{\exp(\beta^\top x_i)}{\sum_{j \in R(t_i)} \exp(\beta^\top x_j)} $$

where $\delta_i=1$ if the account actually churned (event observed), else it is right-censored.

**Why this matters.** A classifier gives $P(\text{churn in 90 days})$; a Cox model gives $P(\text{churn by } t)$ for every $t$, and survival function $S(t|x) = \exp(-\int_0^t h(s|x) ds)$. That lets CSMs plan by *urgency*, not just risk.

**Evaluation.** **Concordance index (C-index)**: the probability that, for a random pair where one churns before the other, the model ranks them in the correct order. 0.5 = random, 1.0 = perfect.

## 5. Expected revenue — BG/NBD + Gamma-Gamma (Fader & Hardie)

Even after we predict churn, we still need **expected remaining revenue** (CLV). For contractual SaaS with monthly billing, BG/NBD generalizes well when you treat *months with renewal* as transactions.

**BG/NBD assumptions.**
- While alive, an account "transacts" (renews) with rate $\lambda \sim \text{Gamma}(r, \alpha)$.
- After each transaction, the account becomes inactive with probability $p \sim \text{Beta}(a, b)$.
- Rates and inactivation probabilities are independent across accounts.

**Closed-form expected transactions** over a horizon $t$, given history $(x, t_x, T)$ ($x$ = number of past transactions, $t_x$ = recency, $T$ = tenure):

$$ E[X(t) \mid x, t_x, T] = \frac{\tfrac{a+b+x-1}{a-1}\left[1 - \left(\tfrac{\alpha+T}{\alpha+T+t}\right)^{r+x} \,_2F_1\!\left(r+x, b+x; a+b+x-1; \tfrac{t}{\alpha+T+t}\right)\right]}{1 + \mathbb{1}(x>0)\,\tfrac{a}{b+x-1}\left(\tfrac{\alpha+T}{\alpha+t_x}\right)^{r+x}} $$

**Gamma-Gamma value model.** Given average spend per transaction $\bar m$ with count $x$, the expected monetary value conditional on alive is:

$$ E[M \mid \bar m, x] = \frac{(p x + q - 1)\, \bar m}{p x + q - 1 - \gamma^{-1}\,(p + q)} $$

after fitting shape parameters $(p, q, \gamma)$ by maximum likelihood.

**12-month CLV for account $i$:**

$$ \widehat{\text{CLV}}_i = E[X_i(12)] \cdot E[M_i \mid \bar m_i, x_i] $$

## 6. Cross-validation
- **Temporal out-of-time split:** train ≤ month $t-6$, validate $t-5 \dots t-3$, test $t-2 \dots t$.
- **Nested CV** for XGBoost hyperparameters (Optuna TPE, 50 trials).
- Cox and BG/NBD: fit on train + val, report on held-out test to prevent leakage.

## 7. Evaluation metrics
| Model | Primary | Secondary |
|-------|---------|-----------|
| XGBoost classifier | PR-AUC, Recall@top-20% | Brier, ECE, ROC-AUC |
| Cox PH | C-index | IBS, time-dependent AUC |
| BG/NBD + Gamma-Gamma | MAPE on 12-mo CLV | Gini on account ranking |

## 8. Interpretability
- **Global:** SHAP bar + beeswarm for the XGBoost classifier.
- **Local:** SHAP waterfall on a random 10 flagged accounts — screenshots in `docs/04_evaluation.md`.
- **Cox coefficients** plotted with 95% CIs.
- **What-if:** simulate "reduce support tickets by 50%" on top-100 at-risk accounts, show Δ predicted survival.

## 9. References
- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, 2016.
- Cox, *Regression Models and Life-Tables*, 1972.
- Fader, Hardie & Lee, *Counting Your Customers the Easy Way: An Alternative to the Pareto/NBD Model*, 2005.
- Fader & Hardie, *The Gamma-Gamma Model of Monetary Value*, 2013.
- Harrell et al., *Evaluating the Yield of Medical Tests* (C-index), 1982.
