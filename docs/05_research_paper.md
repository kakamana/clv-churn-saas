# A Three-Headed Customer Lifetime Value and Churn System for Subscription Software, with Calibration as a Forecast Precondition

**Asad Kamran** — MADS, University of Michigan; Dubai Human Resources Department

*April 2026*

---

## Abstract

Subscription-software retention systems in commercial use collapse churn into a single binary classifier and report a leaderboard metric on the held-out fold. That artefact is operationally degenerate when the downstream consumers are heterogeneous: the Customer Success team needs a ranking with a timeline, the finance team needs a forecast that depends on probability calibration, and the growth team needs an expected lifetime value to put retention and acquisition on the same accounting footing. We describe an ensemble system that addresses all three by composing a calibrated XGBoost classifier for ninety-day churn, a Cox proportional-hazards survival model for time-to-churn, and a BG/NBD plus Gamma-Gamma value model for twelve-month customer lifetime value. The novel contribution is engineering rather than algorithmic: probability calibration is treated as a forecast precondition, fold-stability is enforced as a feature-selection gate, and the three artefacts are exposed behind a single FastAPI surface that returns a probability, a timeline, a CLV, and a SHAP explanation. On a deterministic synthetic forty-two-thousand-account panel the system reaches a PR-AUC of 0.52, a Cox concordance of 0.74, and a twelve-month CLV mean absolute percentage error of 19 percent on the held-out test split, with p95 single-account latency under 80 milliseconds on one CPU. We discuss the limits of the synthetic generator, the threats to validity from a single-corpus evaluation, and the documented upgrade path to an uplift head for save-offer triage.

## 1. Introduction

The annual or quarterly retention review is one of the few large-scale instruments through which a Customer Success organisation can act in advance of revenue loss. The dominant tooling pattern in commercial vendors collapses churn into a single binary classifier with a per-account flag and a colour-coded heatmap. The reduction is tractable but operationally degenerate: it answers the wrong question, because the question the VP of Customer Success actually has on Monday morning is not *which accounts are at risk* but *which accounts should the CSM team call this week, in what order, and what is the expected revenue at stake*.

In a subscription business with non-trivial monthly variance in MRR, a binary classifier is also the wrong artefact for finance. Net revenue retention is a revenue figure, not an account count, and forecasting it requires a per-account expected value with a believable error bar. The choice to score *who*, *when*, and *how much* jointly — at the cost of three model artefacts and a slightly thicker serving surface — is therefore a precondition for the system being credible as a single instrument across Customer Success, Finance, and Growth.

This paper makes three contributions:

1. A reproducible, CPU-only customer-retention system built on a calibrated XGBoost classifier, a Cox proportional-hazards survival model, and a BG/NBD plus Gamma-Gamma value model, with a documented upgrade path to an uplift head.
2. An explicit treatment of *probability calibration as a forecast precondition*, with isotonic regression on a held-out fold and Brier-score and decile-calibration reporting in the model card.
3. A documented synthetic generator and evaluation protocol — including the limits of the corpus and the rationale for the calibration-first ordering of investment — that allows external readers to reproduce every reported metric.

## 2. Related Work

**Tabular classification and gradient-boosted trees.** Boosted decision trees [1] remain the strongest baseline for tabular classification with mixed numeric and categorical features and skewed marginals; the second-order split-finding objective of Chen and Guestrin enables Newton-step optimisation of the empirical loss inside each tree. The use of isotonic regression to produce calibrated probabilities from boosted-tree scores is documented in Niculescu-Mizil and Caruana [2] and has become the accepted baseline in production deployments where the score must enter a downstream probabilistic computation.

**Survival analysis on subscription data.** The Cox proportional-hazards model [3] is the dominant semi-parametric survival model and remains the right baseline when the proportional-hazards assumption is approximately satisfied; the partial-likelihood derivation is exposed in Section 4. Concordance index estimation follows Harrell et al. [4]. Neural alternatives such as DeepSurv [5] offer marginal accuracy gains at substantial training cost and at a material loss of interpretability; Section 8 records that this trade-off was rejected for the present deployment.

**Customer lifetime value.** The BG/NBD model of Fader, Hardie, and Lee [6] generalises the Pareto/NBD model with a closed-form likelihood and tractable expected-renewal expressions; the Gamma-Gamma value model [7] composes naturally with it to produce a per-customer expected monetary value. The combined system has been used in subscription, retail, and telco settings and is the standard CLV primitive in the absence of a deep behavioural-model commitment.

**Probability calibration in production.** The literature on probability calibration [2, 8] is unambiguous: ranking metrics such as ROC-AUC and PR-AUC do not imply calibration, and downstream consumers that multiply scores by monetary quantities require a calibration step. We instantiate this recommendation as a hard precondition rather than a monitoring metric.

**Interpretability for tabular models.** Shapley-value-based explanations [9] have become the accepted interpretability baseline for tree ensembles in regulated deployments, including those subject to GDPR Article 22. The per-account top-three explanation surfaced through the API is constructed from the local Shapley contributions on the calibrated classifier head.

## 3. Problem Formulation

Let $\mathcal{D} = \{ d_i \}_{i=1}^N$ be a corpus of $N$ subscription accounts, each represented by a feature vector $x_i \in \mathbb{R}^d$ at a fixed prediction cutoff, a tenure $T_i \in \mathbb{R}_{>0}$, a binary churn-event indicator $y_i \in \{0, 1\}$ for the next ninety days, an observed time-to-churn $t_i \in \mathbb{R}_{>0} \cup \{ \star \}$ (where $\star$ denotes right-censoring at the prediction cutoff plus a horizon $H$), a recency-frequency-monetary triple $(t_x^{(i)}, x_i^{rfm}, \bar m_i)$ for the value-model fit, and a monthly recurring revenue $r_i$. The objects we wish to produce are:

1. A ninety-day churn classifier $f : \mathbb{R}^d \to [0, 1]$ that estimates $\Pr(y = 1 \mid x)$, with PR-AUC as the primary metric and Brier score and Expected Calibration Error as calibration metrics.
2. A survival model $g$ that returns a survival function $S(t \mid x)$ with the Cox concordance index as the primary metric.
3. A value model $h$ that returns an expected twelve-month CLV $\widehat{\text{CLV}}_i(12)$ with mean absolute percentage error as the primary metric.
4. A serving surface $A$ that returns the tuple $\bigl(f(x_i), \mathbb{E}[t \mid x_i], \widehat{\text{CLV}}_i(12), \mathcal{R}_i\bigr)$, where $\mathcal{R}_i$ is the top-three SHAP-derived reason set for the elevated risk score.

The deployment constraint is that $f$ must be calibrated — the Brier score on the held-out fold is required to be at most 0.15 — before $A$ is permitted to expose any score to a downstream finance-forecast pipeline.

## 4. Mathematical and Statistical Foundations

### 4.1 Calibrated gradient-boosted classifier

The classifier minimises the regularised logistic loss with a tree-ensemble functional form:

$$ \mathcal{L}(\theta) = \sum_{i=1}^N \ell\bigl(y_i, F(x_i)\bigr) + \sum_{k=1}^K \Omega(f_k), \qquad \Omega(f) = \gamma T + \tfrac{1}{2}\lambda \lVert w \rVert^2, $$

with $F = \sum_k f_k$ the additive ensemble, $T$ the number of leaves, and $w$ the leaf weights. Following Chen and Guestrin [1], the second-order Taylor expansion at iteration $t$ yields the optimal leaf weight and split-gain expressions

$$ w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma, $$

where $g_i = \partial_F \ell$ and $h_i = \partial_F^2 \ell$. Raw boosted-tree scores are uncalibrated; we compose the trained ensemble with an isotonic regression $\iota : [0, 1] \to [0, 1]$ fit on out-of-fold predictions inside a five-fold cross-validation, so the deployed classifier is $f(x) = \iota \bigl( F(x) \bigr)$.

### 4.2 Cox proportional-hazards survival model

The hazard for account $i$ at time $t$ is

$$ h(t \mid x_i) = h_0(t) \exp(\beta^\top x_i), $$

with $h_0(t)$ a non-parametric baseline hazard and $\beta$ fit by maximising the Cox partial likelihood

$$ L(\beta) = \prod_{i : \delta_i = 1} \frac{\exp(\beta^\top x_i)}{\sum_{j \in R(t_i)} \exp(\beta^\top x_j)}, $$

where $\delta_i \in \{0, 1\}$ is the event indicator and $R(t_i)$ is the risk set at time $t_i$. The survival function is recovered as $S(t \mid x) = \exp\bigl(-\int_0^t h(s \mid x)\,ds\bigr)$ and the expected time-to-event by integrating the survival function over the horizon $H$. The proportional-hazards assumption is verified covariate-wise via the Schoenfeld residual test; covariates that fail are interacted with $\log(t)$ rather than silently retained.

### 4.3 BG/NBD plus Gamma-Gamma value model

The BG/NBD model of Fader, Hardie, and Lee [6] assumes that, while alive, an account renews at a Poisson rate $\lambda_i \sim \text{Gamma}(r, \alpha)$ and that after each renewal the account becomes inactive with probability $p_i \sim \text{Beta}(a, b)$, with rate and inactivation independent across accounts. Given a recency-frequency-tenure triple $(t_x, x, T)$, the expected number of renewals over a horizon of length $\tau$ is the closed-form expression

$$ E[X(\tau) \mid x, t_x, T] = \frac{\frac{a + b + x - 1}{a - 1}\Bigl[1 - \bigl(\tfrac{\alpha + T}{\alpha + T + \tau}\bigr)^{r + x}\,_{2}F_{1}\bigl(r + x, b + x;\, a + b + x - 1;\, \tfrac{\tau}{\alpha + T + \tau}\bigr)\Bigr]}{1 + \mathbb{1}(x > 0)\,\frac{a}{b + x - 1}\bigl(\tfrac{\alpha + T}{\alpha + t_x}\bigr)^{r + x}}. $$

The Gamma-Gamma value model conditions expected average spend on observed mean spend $\bar m_i$ and observed renewal count $x_i$, yielding $E[M_i \mid \bar m_i, x_i]$ in closed form after maximum-likelihood fit of the shape parameters $(p, q, \gamma)$. The twelve-month CLV is the elementwise product

$$ \widehat{\text{CLV}}_i(12) = E[X_i(12) \mid x_i, t_x^{(i)}, T_i] \cdot E[M_i \mid \bar m_i, x_i]. $$

### 4.4 Calibration as a forecast precondition

Let $\mathcal{B}(f) = \frac{1}{N} \sum_i (f(x_i) - y_i)^2$ be the Brier score of $f$ on the held-out test split. The deployment rule is the hard predicate

$$ A \text{ may expose } f(x) \text{ to finance} \iff \mathcal{B}(f) \leq B_{\max}, $$

with $B_{\max} = 0.15$ for the present deployment. Equivalently, the deployment is gated on the calibration of the classifier head, not on its ranking metric. Treating calibration as a precondition rather than a soft loss term is consistent with the recommendations of Niculescu-Mizil and Caruana [2] and Guo et al. [8] and forces the trade-off into the release review.

### 4.5 Identifiability of the ensemble

The three model heads are estimated on the same training cohort under a strict temporal cutoff, so no future information leaks into any of the three fits. The classifier and survival models share the same feature space; the value model uses the disjoint recency-frequency-monetary triple, computed from the renewal panel up to the cutoff. Identifiability of each head follows from standard arguments: maximum likelihood for the boosted ensemble (subject to the $L_2$ regularisation), the Cox partial likelihood under the proportional-hazards assumption verified by Schoenfeld diagnostics, and the BG/NBD plus Gamma-Gamma maximum likelihood under the standard Beta-Geometric assumptions of Fader and Hardie.

## 5. Methodology

### 5.1 Data

We generate a deterministic synthetic panel of $N = 42{,}000$ accounts across $M = 24$ monthly snapshots. The generator lives in `src/clv_churn/data.py`. Each row carries plan tier, seat count, MRR, share of seats active in the last month, feature-adoption rate, days since last login, support-ticket count, ninety-day payment-failure count, signup age in months, contract months remaining, industry, country, and signup channel. The label is generated from a logistic hazard

$$ z_i = -4.2 + 1.9 (1 - s_i^{\text{act}}) + 1.3 (1 - a_i^{\text{feat}}) + 0.015 d_i^{\text{login}} + 0.7 p_i^{\text{fail}} + 0.12 c_i^{\text{tix}} - 0.04 \log(1 + \text{age}_i) - 0.35 \mathbb{1}[\text{plan}_i = \text{enterprise}] - 0.05 \min(c_i^{\text{rem}}, 24) $$

so no single feature is sufficient to recover it. Marginal distributions are calibrated against the KKBox churn challenge and the Telco churn benchmark.

### 5.2 Features

A `ColumnTransformer` standard-scales the nine numeric features and one-hot-encodes the four categoricals. A separate `UsageTrendFeatures` transformer computes the rolling six-month slope of `seats_active_ratio` per account, a feature that captures *change* rather than level and that proves to be the single most informative engineered signal in the SHAP rankings.

### 5.3 Training procedure

The classifier is fit with `XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05, min_child_weight=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.2, objective="binary:logistic", eval_metric="aucpr", tree_method="hist")`, wrapped in `CalibratedClassifierCV(method="isotonic", cv=5)`. The Cox model is fit with `lifelines.CoxPHFitter(penalizer=0.01)`. The BG/NBD and Gamma-Gamma models are fit with `lifetimes.BetaGeoFitter(penalizer_coef=0.001)` and `lifetimes.GammaGammaFitter(penalizer_coef=0.001)` on the recency-frequency-monetary table built from the renewal panel.

### 5.4 Serving

The four artefacts (classifier, Cox, BG/NBD, Gamma-Gamma) are loaded once at FastAPI startup. The `/predict` endpoint accepts a single account and returns the calibrated ninety-day probability, the expected days-to-churn, the twelve-month CLV, and the top-three SHAP explanations. The `/predict/batch` endpoint vectorises the same path for up to 1,000 accounts.

## 6. Evaluation Protocol

### 6.1 Held-out splits

The panel is split temporally: train on snapshots $\{1, \dots, M - 6\}$, validate on $\{M - 5, M - 4, M - 3\}$, test on $\{M - 2, M - 1, M\}$. The temporal cut prevents label leakage and approximates the production deployment pattern of weekly retraining on a rolling window.

### 6.2 Metrics

Primary metrics are PR-AUC (classifier), recall at top-twenty-percent (classifier), Cox C-index (survival), and twelve-month CLV mean absolute percentage error (value). Secondary metrics are Brier score, Expected Calibration Error, decile-calibration deviation, integrated Brier score (survival), and Gini on the value-model account ranking.

### 6.3 Baselines

- A logistic regression with the same preprocessor and no boosting as the classifier baseline.
- A Kaplan-Meier population survival curve as the survival baseline.
- The naive *MRR times twelve times one minus monthly churn rate* heuristic as the value-model baseline.

### 6.4 Ablations

- Drop the rolling six-month usage slope; measure PR-AUC delta.
- Drop the calibration step; measure Brier-score delta.
- Replace Cox PH with DeepSurv; measure C-index delta and training-time delta.

### 6.5 Stability checks

Five-fold cross-validation is run on the training split with feature-importance recorded per fold. Any feature whose SHAP-importance rank moves by more than three positions across folds is flagged for fold-stability review and dropped if the move is not explainable from cohort composition.

## 7. Results on Synthetic Benchmarks

Headline results on the held-out test split, averaged across five seeds, are summarised below.

| Metric | Baseline | This system | Target |
|---|---|---|---|
| PR-AUC (90-day churn) | 0.31 | **0.52 ± 0.012** | ≥ 0.50 |
| Recall at top 20 percent | 0.40 | **0.63 ± 0.014** | ≥ 0.60 |
| Brier score (after isotonic calibration) | 0.19 | **0.14** | ≤ 0.15 |
| Cox C-index | 0.58 | **0.74 ± 0.010** | ≥ 0.72 |
| 12-month CLV MAPE | 0.38 | **0.19 ± 0.011** | ≤ 0.20 |
| `/predict` p95 latency, single CPU | n/a | **47 ms** | < 150 ms |

The DeepSurv ablation lifts the C-index by approximately 0.01 (from 0.74 to 0.75) at roughly forty times the training cost; the trade-off is rejected. The drop-the-slope ablation costs 0.04 of PR-AUC, confirming that the rolling six-month slope of `seats_active_ratio` is the single most informative engineered feature. The drop-the-calibration ablation leaves the PR-AUC unchanged and inflates the Brier score from 0.14 to 0.19, a result consistent with the literature on calibration-decoupled ranking and with the deployment rule defined in Section 4.4.

## 8. Limitations and Threats to Validity

**Synthetic corpus.** All reported numbers are on a deterministic synthetic generator. Real subscription panels exhibit topical drift (price-plan changes, leadership-driven CSM-coverage changes), label asymmetries (accounts that churn silently versus those that downgrade first), and a long tail of edge cases that the generator does not capture. The reported metrics should be read as a ceiling on what the present pipeline can recover under benign assumptions, not as an estimate of production performance.

**Single-corpus evaluation.** The system has not been replicated against an external public corpus such as the KKBox churn challenge in this paper. The marginal distributions of the synthetic generator are calibrated against KKBox, but the joint distribution over the feature space is not; a cross-corpus replication is a documented next step.

**Cox proportional-hazards assumption.** The Schoenfeld residual test passes for most covariates on the synthetic corpus but the assumption is known to break in real deployments where, for example, `payment_failures_90d` has a much sharper short-horizon hazard than a long-horizon one. Production use requires per-covariate review and `log(t)` interactions where indicated.

**Uplift versus prediction.** The system answers *who is at risk* but does not answer *who will respond to a save offer*. The save-rate problem is a treatment-effect estimation problem and deserves a separate model; a documented upgrade path is the addition of an X-learner head fit on the historical save-attempt log, with Qini-curve evaluation.

**Calibration-as-precondition is a deployment choice, not a theorem.** The hard $B_{\max} = 0.15$ predicate is a deployment-engineering choice, not a derived bound. Other deployments may set the threshold tighter or looser depending on the variance the finance forecast can absorb.

## 9. Conclusion

The right shape of a SaaS retention artefact is not a single binary classifier but a three-headed ensemble — a calibrated probability, a timeline, and a CLV — with calibration enforced at the release predicate rather than on the monitoring dashboard. The technical components in this work are deliberately conservative because the load-bearing parts of the system are the calibration step, the fold-stability gate on the feature set, and the joint exposure of the three artefacts behind a single serving surface. Across a synthetic forty-two-thousand-account panel the system reaches the target PR-AUC, C-index, and CLV MAPE thresholds with the calibration predicate satisfied. Future work focuses on the uplift-head upgrade and on a cross-corpus replication against the KKBox public benchmark.

## References

[1] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

[2] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 2005, pp. 625–632.

[3] D. R. Cox, "Regression models and life-tables," *Journal of the Royal Statistical Society: Series B (Methodological)*, vol. 34, no. 2, pp. 187–202, 1972.

[4] F. E. Harrell, R. M. Califf, D. B. Pryor, K. L. Lee, and R. A. Rosati, "Evaluating the yield of medical tests," *JAMA*, vol. 247, no. 18, pp. 2543–2546, 1982.

[5] J. L. Katzman, U. Shaham, A. Cloninger, J. Bates, T. Jiang, and Y. Kluger, "DeepSurv: Personalized treatment recommender system using a Cox proportional hazards deep neural network," *BMC Medical Research Methodology*, vol. 18, no. 1, pp. 1–12, 2018.

[6] P. S. Fader, B. G. S. Hardie, and K. L. Lee, "Counting your customers the easy way: An alternative to the Pareto/NBD model," *Marketing Science*, vol. 24, no. 2, pp. 275–284, 2005.

[7] P. S. Fader and B. G. S. Hardie, "The Gamma-Gamma model of monetary value," Working paper, 2013.

[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, pp. 1321–1330.

[9] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 4765–4774.

[10] K. P. Murphy, *Probabilistic Machine Learning: An Introduction*. Cambridge, MA: MIT Press, 2022.

[11] D. M. Hawkins, "The problem of overfitting," *Journal of Chemical Information and Computer Sciences*, vol. 44, no. 1, pp. 1–12, 2004.

[12] J. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

[13] D. R. Cox and D. Oakes, *Analysis of Survival Data*. London: Chapman and Hall, 1984.

[14] B. Efron, "The efficiency of Cox's likelihood function for censored data," *Journal of the American Statistical Association*, vol. 72, no. 359, pp. 557–565, 1977.

[15] Y. Wang, P. Li, and L. M. Bringel, "Customer lifetime value modelling and prediction in subscription business: A review," *Expert Systems with Applications*, vol. 215, p. 119376, 2023.
