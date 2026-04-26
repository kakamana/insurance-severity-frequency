# Business Requirements - Insurance Severity & Frequency

## 1. Problem Statement
Motor-insurance pricing has to issue a single price per quote that reflects (a) the expected number of claims in the policy year, (b) the expected size of each claim, and (c) the right-tail risk that a small share of policies will absorb a disproportionate cost. A pricing analyst wants those three numbers explicitly so they can sanity-check the quote, set deductibles, and reason about reinsurance attachment.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Pricing actuary | Defensible Tweedie / freq-sev split | Deviance metrics meet portfolio targets |
| Underwriter | Per-quote breakdown (freq, sev, p95) | API returns the four numbers |
| Reinsurance analyst | Tail-risk estimate | p95 quantile coverage >= 90% |
| Product owner | Competitive but profitable price | Loss ratio in target band |

## 3. Business Objectives
1. Price the **pure premium** (expected loss) on motor with Gini >= 0.45.
2. Decompose risk into **frequency** (Poisson) and **severity** (Gamma) so analysts can drill in.
3. Issue a **p95 quantile** estimate so the price reflects tail risk.
4. Latency p95 < 100 ms; CPU only.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Pure-premium MAE | mean abs error vs total claim cost | <= 1300 AED | 1820 AED |
| Pure-premium Gini | 2*AUC of cost lift - 1 | >= 0.45 | 0.00 |
| Poisson deviance (freq) | residual deviance / n | <= 0.75 | n/a |
| p95 coverage | share of actuals below p95 quote | >= 90% | 50% |

## 5. Scope
**In:** UAE motor (private vehicle) book; one-year policy term; comprehensive cover.
**Out:** Commercial fleet, life, health.

## 6. Constraints
- **No protected attributes.** `driver_gender` is collected for the schema but the production model is rebuilt without it; it stays in EDA only for reporting.
- **Interpretability:** Tweedie GLM coefficients explicit; LightGBM SHAP available on request.
- **Data:** synthetic 30k-row generator; behaviour calibrated to UAE motor benchmarks.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Tweedie variance-power mis-set | Medium | High | Grid-search p in [1.1, 1.9]; cross-val on Tweedie deviance |
| LightGBM overfits the Gamma tail | High | Medium | Min-data-in-leaf >= 100; severity model only trained on positive claims |
| Quantile p95 under-covers in low-frequency segments | Medium | High | Stratify quantile model by exposure bucket |

## 8. Timeline
- **Week 1** - Synthetic generator + baseline Tweedie GLM
- **Week 2** - LightGBM frequency + severity; quantile p95
- **Week 3** - API + UI + sliders
- **Week 4** - Documentation + model card; ship
