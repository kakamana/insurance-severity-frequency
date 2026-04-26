# Data Sources - Insurance Severity & Frequency

## Primary

| # | Source | URL | Use |
|---|---|---|---|
| 1 | Synthetic generator | `src/ins_sev_freq/data.py` | 30,000-row UAE motor book |

## Reference / drop-in benchmarks

| Source | URL | Use |
|---|---|---|
| swissRe / `freMTPL2` | https://www.openml.org/d/41215 | Standard motor MTPL benchmark; same Tweedie structure |
| French Motor Third-Party Liability | https://www.openml.org/d/41214 | Companion frequency dataset |
| UAE Insurance Authority - Annual Statistics | https://www.ia.gov.ae/ | Loss-ratio benchmarks for sanity-checking pure-premium output |

## Reproducing
```bash
python -m ins_sev_freq.data
```
