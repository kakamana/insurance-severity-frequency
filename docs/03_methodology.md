# Methodology - Insurance Severity & Frequency

Three models, all interpretable in actuary terms.

---

## 1. Tweedie GLM (one-shot pure premium)

The Tweedie family has variance $\text{Var}(Y) = \phi \mu^p$. For $p \in (1, 2)$ Y is a compound Poisson-Gamma: a positive count of Gamma-distributed claims. We fit

$$ \log \mu_i = x_i^\top \beta + \log e_i, $$

where $e_i$ is the exposure (years on cover), included as an offset. We grid-search the variance power $p$ in $\{1.1, 1.3, 1.5, 1.7, 1.9\}$ and pick the value minimising out-of-fold Tweedie deviance.

Implementation: `statsmodels.GLM(family=Tweedie(var_power=p))`.

## 2. Frequency-severity decomposition

### Frequency (Poisson, with exposure offset)

LightGBM with `objective='poisson'`. The score is the log of expected count; we add `log(exposure_yrs)` as an init-score offset so

$$ E[N_i] = \exp(\hat f(x_i) + \log e_i) = e_i \cdot \exp(\hat f(x_i)). $$

### Severity (Gamma, positive claims only)

We filter to rows with `claims_count > 0` and fit LightGBM with `objective='gamma'` on per-claim severity = `total_claim_amt / claims_count`.

### Pure premium = freq * sev

$$ \hat E[L_i] = \hat E[N_i] \cdot \hat S_i. $$

We compare this composite estimator against the one-shot Tweedie GLM on test deviance + Gini.

## 3. Quantile p95 (tail)

LightGBM with `objective='quantile', alpha=0.95` directly on `total_claim_amt`. Used to surface the right-tail estimate alongside the expected loss.

## 4. Cross-validation

- Stratified 5-fold on `claims_count > 0` so each fold sees the same share of positive claims.
- Tweedie variance-power tuning is folded into the same CV.

## 5. Evaluation metrics

| Model | Primary | Secondary |
|---|---|---|
| Tweedie GLM | Tweedie deviance, Gini | MAE, lift-curve concentration |
| LGBM frequency | Poisson deviance | MAE on count |
| LGBM severity | Gamma deviance | MAPE on positive-claim severity |
| LGBM quantile | empirical coverage | pinball loss |

## 6. Interpretability

- **Tweedie GLM coefficients** with 95% CIs; sign conventions documented per feature.
- **LightGBM feature importance** + SHAP summary on a 1k-row sample.
- **Lift chart** ordered by predicted pure premium - the actuary's go-to plot.

## 7. References

- Wuthrich & Buser, *Data Analytics for Non-Life Insurance Pricing*.
- Yang, Qian & Zou, *Insurance Premium Prediction via Gradient Tree-Boosted Tweedie Compound Poisson Models*.
- Henckaerts, Antonio et al., *Boosting Insights in Insurance Tariff Plans*.
