# Data Card - Insurance Severity & Frequency

## Dataset
- **Source:** synthetic generator at `src/ins_sev_freq/data.py`.
- **Rows:** 30,000 policies (deterministic, seed=42).
- **License:** MIT.

## Schema

| Field | Type | Description |
|---|---|---|
| policy_id | str | Pseudonymous ID `P-000001` |
| exposure_yrs | float | Years on cover (typically 1.0; some 0.25-0.75) |
| vehicle_age | int | 0-25 |
| region | str | UAE emirate |
| driver_age | int | 18-80 |
| driver_gender | str | M / F (collected for EDA, excluded from model) |
| claims_count | int | Poisson(lambda(x) * exposure) |
| total_claim_amt | float | Sum of claim severities (AED); 0 if no claims |

## Distributional design
- `claims_count` ~ Poisson(lambda(x) * exposure).
- Per-claim severity ~ Gamma(shape=2.0, scale=mu(x) / 2.0).
- Total = Tweedie compound Poisson-Gamma -> ~88% zero claims, skewed Gamma tail.

## Splits
60/20/20 train/val/test, stratified on `claims_count > 0`.

## Reproducing
```bash
python -m ins_sev_freq.data
```
Outputs:
- `data/processed/policies.parquet`
- `data/processed/policies_{train,val,test}.parquet`
