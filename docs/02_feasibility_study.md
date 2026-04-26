# Feasibility Study - Insurance Severity & Frequency

## 1. Data feasibility
- **Source:** synthetic generator at `src/ins_sev_freq/data.py` (30,000 rows, deterministic seed=42).
- **Realism:**
  - `claims_count` ~ Poisson with mean dependent on driver age, vehicle age, region.
  - `total_claim_amt` = sum of `claims_count` Gamma draws (per-claim severity), so the marginal is Tweedie-shaped (mass at zero, skewed positive).
  - `exposure_yrs` is the policy duration (typically 1.0 with some short-term policies).
- **Public benchmarks for sanity:** swissRe motor MTPL (`freMTPL2`) - same structure, drop-in.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Pure premium: statsmodels Tweedie GLM (variance power 1.5)
  - Frequency: LightGBM with Poisson objective + exposure offset
  - Severity (positive claims only): LightGBM with Gamma objective
  - Tail: LightGBM quantile (alpha=0.95)
- **Compute:** 1 CPU; total training under 60 seconds on 30k rows.
- **Serving:** four small joblib pickles; FastAPI quote endpoint composes them.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x small CPU container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

**Value:** A 5% pure-premium accuracy improvement on a 200M AED motor book translates into ~10M AED of avoided mis-pricing per year.

## 4. Operational feasibility
- **Retraining:** quarterly; trigger on pure-premium MAE drift > 10% on rolling 90-day window.
- **Monitoring:** loss ratio per region / vehicle-age bucket; Tweedie deviance; quantile coverage.

## 5. Ethical / legal feasibility
- `driver_gender` collected in the schema but excluded from the pricing model.
- No PII in the synthetic book; production deployment expects already-pseudonymized policy IDs.

## 6. Recommendation
**Go.** Tweedie + freq-sev is the standard motor-pricing pattern; the synthetic generator unblocks the demo end-to-end; the API exposes all three actuary-relevant numbers per quote.
