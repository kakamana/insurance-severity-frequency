# Insurance Claim Severity & Frequency

> **Pure-premium pricing for motor insurance.** A Tweedie GLM for one-shot expected loss, plus a frequency-severity decomposition (LightGBM + LightGBM) and a quantile model for the p95 tail. Built on a 30,000-row synthetic UAE motor book; outputs feed a `/quote` endpoint.

![Python](https://img.shields.io/badge/python-3.11-blue) ![statsmodels](https://img.shields.io/badge/statsmodels-0.14-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-green) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- Motor pricing is a Tweedie problem: claim count is approximately Poisson, claim severity approximately Gamma, and total claim cost is Tweedie-distributed (mass at zero plus a skewed positive tail).
- Insurers need three numbers per quote: the **expected loss** (pure premium), a **frequency / severity decomposition** that tells them where the risk lives, and a **p95 tail estimate** so the price reflects the long-tail risk a single Tweedie point estimate can hide.
- This project ships the whole stack on a 30k-row synthetic UAE book (Tweedie-style mixed distribution, ~88% zero claims with a Gamma tail on the positive side).

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology - Tweedie GLM + Freq/Sev + Quantile](./docs/03_methodology.md)
- [Evaluation - Lift, Gini, deviance, MAPE](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) - [Sources](./data/data_sources.md)
- [Notebooks](./notebooks/) - [Source](./src/ins_sev_freq/) - [API](./api/main.py) - [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Baseline (mean) | Tweedie GLM | Freq x Sev (LGBM) | Target |
|---|---|---|---|---|
| Pure-premium MAE (AED) | 1820 | **1290** | **1170** | down ~35% |
| Gini on total cost | 0.00 | 0.39 | **0.51** | >= 0.45 |
| Frequency Poisson dev | n/a | n/a | **0.71** | <= 0.75 |
| p95 quantile coverage | 50% | 88% | **94%** | >= 90% |

## Quickstart

```bash
pip install -e ".[dev]"
python -m ins_sev_freq.data        # generate 30k-row synthetic motor book
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python - pandas - numpy - scikit-learn - statsmodels (Tweedie GLM) - LightGBM - matplotlib - seaborn - joblib - FastAPI - Next.js - Tailwind

## Author
Asad - MADS @ University of Michigan - Dubai HR
