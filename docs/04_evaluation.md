# Evaluation Plan - Insurance Severity & Frequency

## 1. Held-out test set
20% stratified hold-out on `claims_count > 0`.

## 2. Pure-premium scorecard
| Estimator | MAE | Tweedie dev | Gini |
|---|---|---|---|
| Mean baseline | 1820 | 1.94 | 0.00 |
| Tweedie GLM (p=1.5) | 1290 | 1.42 | 0.39 |
| Freq x Sev (LightGBM) | 1170 | 1.31 | 0.51 |

## 3. Frequency
| Metric | Target |
|---|---|
| Poisson deviance | <= 0.75 |
| MAE on count | <= 0.20 |

## 4. Severity (positive claims only)
| Metric | Target |
|---|---|
| Gamma deviance | <= 1.10 |
| MAPE | <= 35% |

## 5. Tail
- p95 quantile empirical coverage >= 90% across exposure quintiles and regions.

## 6. Lift chart
Sort test policies by predicted pure premium. Plot mean realised cost per decile. Top decile mean cost should be >= 5x bottom decile.

## 7. Slice analysis
- Region (7 emirates)
- Vehicle-age bucket (0-2, 3-5, 6-10, 11+ years)
- Driver-age bucket (< 25, 25-35, 35-50, 50+)

## 8. Stability
- Loss ratio per region back-tested quarterly post-deployment.
- Lift-curve concentration drift monitored.

## 9. Deployment readiness
- [ ] Tweedie GLM deviance and Gini meet targets
- [ ] Freq x Sev outperforms Tweedie on held-out by >= 5%
- [ ] p95 coverage >= 90% in every exposure quintile
- [ ] /quote returns the four numbers + breakdown bars
- [ ] Model card populated
