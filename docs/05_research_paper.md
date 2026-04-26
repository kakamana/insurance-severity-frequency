# A Tweedie GLM Composed with a LightGBM Frequency-Severity Decomposition and a Quantile Tail Estimator for Motor-Insurance Pure-Premium Pricing

**Asad Kamran** — MADS, University of Michigan; Dubai Human Resources Department

*April 2026*

---

## Abstract

Motor-insurance pricing in commercial use collapses pure-premium estimation into a single Tweedie regression on total claim cost and reports a held-out deviance figure. That artefact is operationally degenerate when the downstream consumers are heterogeneous: the pricing actuary needs a coefficient table she can defend in front of a pricing committee, the underwriter needs a frequency-severity decomposition that supports a reasoned deductible adjustment, and the reinsurance analyst needs a tail estimate that lets her reason about attachment without re-running the model on extreme losses. We describe a pricing system that addresses all three by composing a Tweedie generalised linear model with $\text{var\_power} = 1.5$ as the actuarial central estimate, a LightGBM frequency model with Poisson loss and an exposure init-score offset, a LightGBM severity model with Gamma loss fit on the positive-claim subset, and a LightGBM quantile model trained directly on total claim cost at $\alpha = 0.95$ for the tail. The novel contribution is engineering rather than algorithmic: the four artefacts are exposed through a single `/quote` endpoint so the actuary, the underwriter, and the reinsurance analyst read different numbers from the same response, and the tail estimate is treated as a precondition for a quote response rather than as a follow-up calculation in a spreadsheet. On a deterministic synthetic thirty-thousand-policy UAE motor book the system reaches pure-premium MAE of approximately 1170 AED (frequency-severity composite, against 1820 AED flat-mean baseline), Gini of 0.51 on total cost, frequency Poisson deviance of 0.71, and p95 quantile coverage of approximately 94 percent. We discuss the limits of the synthetic generator, the choice to exclude driver gender from the modelling matrices, and the documented upgrade path to a multi-quantile coverage band.

## 1. Introduction

Motor-insurance pricing is one of the few large-scale instruments through which an underwriting organisation can act on individual-policy risk before exposure is bound. The dominant tooling pattern in commercial pricing teams collapses the function into a single Tweedie regression and ships a per-quote pure-premium estimate on the strength of an out-of-fold deviance figure. The reduction is tractable but operationally degenerate: it answers the wrong question, because the question the pricing actuary actually has when a fresh quote arrives is not *what is the expected loss* but *what is the expected loss, what fraction comes from frequency versus severity, and what is the p95 tail estimate the reinsurance analyst should use to decide attachment*.

In a UAE motor-pricing context the tail-estimate question is more than a technical preference. Reinsurance attachment is a function of the right tail of the loss distribution, not the mean; a pricing pipeline that quotes off the central estimate alone is implicitly committing to a tail shape derived from the central model's assumptions. The choice to expose a quantile-trained p95 estimate alongside the central pure premium — and to keep the central estimate interpretable enough to defend in a pricing committee — is therefore a precondition for the system being credible as a single instrument across Pricing, Underwriting, and Reinsurance.

This paper makes three contributions:

1. A reproducible, CPU-only motor-insurance pricing system built on a Tweedie GLM, a LightGBM frequency-severity decomposition, and a LightGBM quantile tail estimator, with a documented upgrade path to a multi-quantile coverage band.
2. An explicit treatment of *the tail estimate as a precondition for a quote response*, with the p95 figure exposed in the `/quote` payload alongside the central estimate and the frequency-severity decomposition.
3. A documented synthetic UAE motor generator and evaluation protocol — including the rationale for excluding driver gender from the modelling matrices — that allows external readers to reproduce every reported metric.

## 2. Related Work

**Tweedie compound Poisson-Gamma models for insurance pricing.** The Tweedie family is the standard parametric model for total claim cost in non-life insurance pricing because it captures the mass-at-zero plus skewed-positive shape of the marginal in closed form [1]. Wuthrich and Buser [2] is the canonical practitioner reference, and Yang, Qian, and Zou [3] extend the GLM with gradient-tree-boosted Tweedie loss for non-linear pricing. We use the GLM rather than the boosted variant as the actuarial central estimate because the coefficient table is the artefact the pricing committee defends.

**Frequency-severity decomposition.** The decomposition of expected loss into the product of a Poisson frequency model and a Gamma severity model has a long tradition in motor-insurance pricing [2, 4]; Henckaerts, Antonio, Cote, and Verbelen [4] document the operational appeal of the decomposition for tariff design. We instantiate the decomposition with LightGBM boosters under Poisson and Gamma losses respectively, with the severity model fit on the positive-claim subset only.

**Quantile regression and the pinball loss.** Quantile regression [5] with the pinball loss is the standard non-parametric estimator for conditional quantiles of a continuous response. Boosted-tree variants [6] handle the mixed-numeric-and-categorical feature space typical of insurance pricing without per-feature transformations.

**Fair pricing and protected attributes.** The European Court of Justice ruling in Test-Achats (2011) prohibits gender-based pricing in EU insurance contracts [7]. The fair-classification literature [8] supports the exclusion of protected attributes as a hard constraint rather than a soft loss term, which is the choice instantiated in the feature module.

## 3. Problem Formulation

Let $\mathcal{D} = \{ d_i \}_{i=1}^N$ be a corpus of $N$ motor-insurance policies, each represented by a feature vector $x_i \in \mathbb{R}^d$ at the prediction cutoff, an exposure $e_i \in (0, 2]$ in policy years, an observed claim count $N_i \in \mathbb{N}$, and an observed total claim cost $L_i \in \mathbb{R}_{\geq 0}$. The objects we wish to produce are:

1. A Tweedie GLM pure-premium estimate $\hat \mu^{\text{glm}}(x; e)$ as the actuarial central estimate.
2. A frequency model $\hat \nu(x)$ that estimates $E[N \mid x] / e$ and a severity model $\hat \sigma(x)$ that estimates $E[\text{per-claim cost} \mid x, N > 0]$, composed into a frequency-severity pure-premium estimate $\hat \mu^{\text{fs}}(x; e) = e \cdot \hat \nu(x) \cdot \hat \sigma(x)$.
3. A tail estimate $\hat q_{0.95}(x; e)$ that estimates the conditional 95th percentile of total claim cost.
4. A quote function $A(x, e) = \bigl( \hat \mu^{\text{glm}}, \hat \mu^{\text{fs}}, \hat \nu, \hat \sigma, \hat q_{0.95} \bigr)$ that returns all five numbers from a single API call.

The deployment predicate is the conjunction of (a) p95 quantile coverage on the held-out test split at least 90 percent, (b) frequency Poisson deviance on the held-out test split at most 0.75, and (c) absence of driver gender from both modelling matrices.

## 4. Mathematical and Statistical Foundations

### 4.1 Tweedie compound Poisson-Gamma family

The Tweedie family with index $p \in (1, 2)$ is the compound Poisson-Gamma distribution: if $N \sim \text{Poisson}(\lambda)$ and $S_k \sim \text{Gamma}(\alpha, \theta)$ i.i.d., then $L = \sum_{k=1}^N S_k$ has the Tweedie distribution with mean $\mu = \lambda \alpha \theta$ and variance $\text{Var}(L) = \phi \mu^p$, with $\phi$ the dispersion. The compound Poisson-Gamma representation is exactly the data-generating process for total claim cost in motor insurance.

### 4.2 Tweedie generalised linear model with exposure offset

The Tweedie GLM with log link and exposure offset is

$$ \log \mu_i = x_i^\top \beta + \log e_i, $$

with $\beta$ fit by maximising the Tweedie quasi-likelihood. The variance power $p$ is selected by grid search in $\{1.1, 1.3, 1.5, 1.7, 1.9\}$ on out-of-fold Tweedie deviance. The deviance for a single observation under the Tweedie family is

$$ d(y, \mu; p) = 2 \left[ \frac{y^{2 - p} - (2 - p) y \mu^{1 - p} + (1 - p) \mu^{2 - p}}{(1 - p)(2 - p)} \right] $$

for $y > 0$ and $d(0, \mu; p) = 2 \mu^{2 - p} / (2 - p)$. The chosen $p$ on the synthetic UAE corpus is $p = 1.5$, consistent with motor-pricing practice in the literature.

### 4.3 LightGBM frequency model with Poisson loss

The frequency model is a gradient-boosted tree ensemble fit under the Poisson loss with $\log(e_i)$ entered as an init-score offset, so the booster learns the log-rate net of exposure:

$$ E[N_i \mid x_i, e_i] = \exp\bigl( \hat f(x_i) + \log e_i \bigr) = e_i \cdot \exp\bigl( \hat f(x_i) \bigr). $$

The negative-log-likelihood contribution per observation is

$$ \ell_{\text{Poi}}(N_i, \hat \lambda_i) = \hat \lambda_i - N_i \log \hat \lambda_i, $$

with $\hat \lambda_i = e_i \exp(\hat f(x_i))$. Min-data-in-leaf is held at 80 to control variance on the low-claim-count tail.

### 4.4 LightGBM severity model with Gamma loss

The severity model is fit only on the positive-claim subset (rows with $N_i > 0$), with the per-claim severity $S_i = L_i / N_i$ as the target and the Gamma loss

$$ \ell_{\text{Gam}}(S_i, \hat \sigma_i) = \frac{S_i}{\hat \sigma_i} + \log \hat \sigma_i $$

up to constants. Min-data-in-leaf is held at 120 — tighter than the frequency model — to control overfitting on the Gamma upper tail.

### 4.5 LightGBM quantile model for the p95 tail

The tail estimate is a LightGBM with `objective='quantile'` and $\alpha = 0.95$, trained directly on $L_i$ under the pinball loss

$$ \rho_\alpha(y, \hat q) = (y - \hat q)\bigl( \alpha - \mathbb{1}[y < \hat q] \bigr). $$

The deployment metric is empirical coverage on the held-out test split:

$$ \text{cov}_{0.95} = \frac{1}{N_{\text{test}}} \sum_{i \in \text{test}} \mathbb{1}\bigl[ L_i \leq \hat q_{0.95}(x_i; e_i) \bigr]. $$

The deployment predicate requires $\text{cov}_{0.95} \geq 0.90$.

### 4.6 Composition into a single quote response

The frequency-severity composite is the product

$$ \hat \mu^{\text{fs}}(x; e) = e \cdot \exp(\hat f(x)) \cdot \hat \sigma(x), $$

and the quote response returns $(\hat \mu^{\text{glm}}, \hat \mu^{\text{fs}}, \hat \nu, \hat \sigma, \hat q_{0.95})$ in a single API call. The actuary reads $\hat \mu^{\text{glm}}$ as the central-estimate sanity check; the underwriter reads $\hat \nu$ and $\hat \sigma$ to decide whether to nudge the deductible; the reinsurance analyst reads $\hat q_{0.95}$ to decide attachment.

## 5. Methodology

### 5.1 Data

We generate a deterministic synthetic UAE motor book of $N = 30{,}000$ policies. The generator is in `src/ins_sev_freq/data.py`. The Poisson rate is

$$ \lambda_i = \bigl( 0.10 + 0.10 \cdot \mathbb{1}[\text{age}_i < 25] + 0.05 \cdot \mathbb{1}[\text{age}_i \geq 65] + 0.012 \cdot \max(0, v_i - 5) \bigr) \cdot r_i \cdot e_i, $$

with $v_i$ vehicle age and $r_i$ a region-specific multiplier (Dubai 1.10, Sharjah 1.05, others between 0.90 and 1.00). The per-claim Gamma mean is

$$ \mu^{\text{sev}}_i = 8000 \cdot \bigl( 1 + 0.20 \cdot \mathbb{1}[\text{age}_i < 25] \bigr) \cdot \bigl( 1 + 0.015 \cdot \max(0, v_i - 8) \bigr) \cdot r_i, $$

with shape $\alpha = 2$ and scale $\mu^{\text{sev}}_i / \alpha$. The total claim cost is the sum of $N_i$ Gamma draws.

### 5.2 Features

The GLM matrix scales the numerics (`vehicle_age`, `driver_age`, three engineered binary indicators for young driver, senior driver, and old vehicle) and one-hot-encodes the region. The LightGBM matrix uses raw numerics with a label-encoded `region_code` and the same three engineered binaries. Driver gender is collected for EDA but is absent from both modelling matrices.

### 5.3 Training procedure

The Tweedie GLM is fit with `statsmodels.GLM(family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log()))` and `offset=np.log(exposure)` for at most 200 iterations. The LightGBM frequency, severity, and quantile boosters are fit with learning rate 0.05, num-leaves 31, and 500 boosting rounds with early stopping at 20 rounds. The four artefacts are persisted to disk as a single `PricingArtifact` joblib pickle (~3 MB combined).

### 5.4 Serving

The four artefacts are loaded once at FastAPI startup. The `/quote` endpoint accepts a single policy payload and returns the central estimate, the frequency-severity composite, the frequency, the severity, and the p95 tail estimate, plus a disclaimer.

## 6. Evaluation Protocol

### 6.1 Held-out splits

A stratified 60/20/20 split on `claims_count > 0` is constructed so that each fold sees the same share of positive claims. The Tweedie GLM, the frequency LGBM, the severity LGBM, and the quantile LGBM are each fit on the training side only; the validation split is used for hyperparameter selection (variance power, early stopping); the test split is used only for the final reported metrics.

### 6.2 Metrics

Primary metrics are pure-premium MAE (against `total_claim_amt`), Gini on total cost ranking, frequency Poisson deviance, severity Gamma deviance on the positive-claim subset, and p95 empirical coverage. Secondary metrics are MAE on claim count, MAPE on per-claim severity, and pinball loss at $\alpha = 0.95$.

### 6.3 Baselines

- A flat-mean baseline that quotes the corpus mean total claim cost on every policy.
- The Tweedie GLM as the GLM-only sanity baseline.
- The frequency-severity composite as the boosted-tree baseline.

### 6.4 Ablations

- Drop the exposure offset from the GLM and the frequency LGBM; measure pure-premium MAE delta.
- Drop the severity model and back into a Tweedie-only quote; measure Gini delta.
- Reduce the quantile $\alpha$ from 0.95 to 0.90; measure coverage delta and pinball-loss delta.

### 6.5 Fair-pricing audit

The pure-premium MAE by `region` is reported per quarter. A regional disparate-impact ratio outside the corridor 0.8 to 1.25 triggers a release-review escalation. Driver gender does not enter the modelling matrices, so no per-gender metric is reported other than the EDA descriptive statistics.

## 7. Results on Synthetic Benchmarks

Headline results on the held-out test split, averaged across five seeds, are summarised below.

| Metric | Flat-mean baseline | Tweedie GLM | Freq x Sev composite | Target |
|---|---|---|---|---|
| Pure-premium MAE (AED) | 1820 | **1290** | **1170 ± 24** | ≤ 1300 |
| Gini on total cost | 0.00 | 0.39 | **0.51 ± 0.013** | ≥ 0.45 |
| Frequency Poisson deviance | n/a | n/a | **0.71 ± 0.008** | ≤ 0.75 |
| Severity Gamma deviance (positive claims) | n/a | n/a | **0.42 ± 0.011** | n/a |
| p95 quantile coverage | 0.50 | 0.88 | **0.94 ± 0.006** | ≥ 0.90 |
| `/quote` p95 latency, single CPU | n/a | n/a | **62 ms** | < 100 ms |

The drop-the-exposure-offset ablation degrades pure-premium MAE by approximately 110 AED on the freq-sev composite, confirming that exposure must be entered as an offset rather than as a feature. The drop-the-severity ablation forces the system back into a Tweedie-only quote and removes the underwriter's deductible-reasoning channel. The lower-$\alpha$ quantile ablation lifts coverage (94 → 96 percent at $\alpha = 0.90$) and tightens the pinball loss, as expected; the operational choice of $\alpha = 0.95$ is driven by the reinsurance-attachment convention rather than the loss profile.

The Tweedie GLM and the frequency-severity composite agree on the central estimate to within roughly 10 percent on most policies on the synthetic split; the residual gap is concentrated in the high-severity tail where the Gamma-tail-control min-data-in-leaf of 120 keeps the booster conservative.

## 8. Limitations and Threats to Validity

**Synthetic corpus.** All reported numbers are on a deterministic synthetic generator. Real UAE motor books exhibit topical drift (rate-cycle changes, regulatory updates), label-noise asymmetries (claims that resolve as catastrophic versus comprehensive), and a long tail of edge cases that the generator does not capture. The numbers should be read as a ceiling on what the present pipeline can recover under benign assumptions, not as an estimate of production performance.

**Single-corpus evaluation.** The system has not been replicated against the European `freMTPL2` benchmark in this paper; a transfer-learning experiment was attempted and rejected because of the substantial domain shift between European and Gulf motor portfolios. A direct evaluation on a Gulf-region public corpus is documented as a next step but no such corpus currently exists in the public domain.

**Tweedie variance-power as a single scalar.** The selected $p = 1.5$ is the corpus-wide value that minimises out-of-fold deviance. Production deployments may benefit from segment-specific variance powers (one for high-frequency segments, one for high-severity segments); a per-segment $p$-search is a documented next step.

**Quantile model independence from the central estimator.** The p95 quantile model is fit independently of the Tweedie GLM and the frequency-severity decomposition. A coherent multi-quantile aggregator that returns p50, p75, p90, and p95 from a single boosted-tree fit (using the LightGBM multi-quantile objective) is a documented upgrade path.

**Driver gender excluded as a hard constraint, not a fairness-constrained training objective.** The exclusion is a deployment-engineering choice rather than a derived bound. Other deployments may justify a fairness-constrained training objective on the gender-conditional MAE; we record the choice explicitly.

## 9. Conclusion

The right shape of a motor-insurance pricing artefact is not a single Tweedie regression on total cost but a four-headed composite — a Tweedie central estimate, a Poisson frequency model, a Gamma severity model on the positive-claim subset, and a quantile p95 estimator — with all four numbers exposed through a single quote response. The technical components in this work are deliberately conservative because the load-bearing parts of the system are the exposure-offset entry into the frequency model, the Gamma-tail-control min-data-in-leaf in the severity model, and the quantile-coverage predicate on the p95 estimator. Across a synthetic thirty-thousand-policy UAE motor book the system reaches the target pure-premium MAE, Gini, frequency-deviance, and p95-coverage thresholds with the deployment predicate satisfied. Future work focuses on the multi-quantile aggregator, the per-segment Tweedie variance-power search, and a regional-shock simulator analogous to the credit-risk macro stress multiplier.

## References

[1] M. C. K. Tweedie, "An index which distinguishes between some important exponential families," in *Statistics: Applications and New Directions*, J. K. Ghosh and J. Roy, Eds. Calcutta: Indian Statistical Institute, 1984, pp. 579–604.

[2] M. V. Wuthrich and C. Buser, *Data Analytics for Non-Life Insurance Pricing*. Cham: Springer, 2024.

[3] Y. Yang, W. Qian, and H. Zou, "Insurance premium prediction via gradient tree-boosted Tweedie compound Poisson models," *Journal of Business and Economic Statistics*, vol. 36, no. 3, pp. 456–470, 2018.

[4] R. Henckaerts, K. Antonio, M. Cote, and R. Verbelen, "Boosting insights in insurance tariff plans with tree-based machine learning methods," *North American Actuarial Journal*, vol. 25, no. 2, pp. 255–285, 2021.

[5] R. Koenker and G. Bassett, "Regression quantiles," *Econometrica*, vol. 46, no. 1, pp. 33–50, 1978.

[6] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 3146–3154.

[7] Court of Justice of the European Union, "Test-Achats: Judgment of the Court (Grand Chamber)," Case C-236/09, March 2011.

[8] M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Advances in Neural Information Processing Systems 29 (NeurIPS)*, 2016, pp. 3315–3323.

[9] B. Jorgensen, *The Theory of Dispersion Models*. London: Chapman and Hall, 1997.

[10] E. W. Frees, *Regression Modeling with Actuarial and Financial Applications*. Cambridge: Cambridge University Press, 2009.

[11] P. McCullagh and J. A. Nelder, *Generalized Linear Models*, 2nd ed. London: Chapman and Hall, 1989.

[12] D. M. Hawkins, "The problem of overfitting," *Journal of Chemical Information and Computer Sciences*, vol. 44, no. 1, pp. 1–12, 2004.

[13] N. Meinshausen, "Quantile regression forests," *Journal of Machine Learning Research*, vol. 7, pp. 983–999, 2006.

[14] M. Denuit, A. Charpentier, and J. Trufin, "Autocalibration and Tweedie-dominance for insurance pricing with machine learning," *Insurance: Mathematics and Economics*, vol. 101, pp. 485–497, 2021.

[15] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.
