"""Tweedie GLM + LightGBM frequency / severity / quantile."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import (
    add_engineered,
    build_glm_pipeline,
    to_lgbm_matrix,
)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class PricingArtifact:
    glm: object                 # statsmodels GLMResults
    glm_pipeline: object        # sklearn Pipeline (preproc only) used by GLM
    freq: lgb.Booster
    sev: lgb.Booster
    q95: lgb.Booster
    feat_cols: list[str]


def fit_tweedie_glm(train: pd.DataFrame, var_power: float = 1.5):
    import statsmodels.api as sm

    df = add_engineered(train)
    pipe = build_glm_pipeline()
    X = pipe.fit_transform(df)
    y = train["total_claim_amt"].values
    exposure = train["exposure_yrs"].clip(lower=1e-3).values

    Xc = sm.add_constant(np.asarray(X), has_constant="add")
    model = sm.GLM(
        y,
        Xc,
        family=sm.families.Tweedie(var_power=var_power, link=sm.families.links.Log()),
        offset=np.log(exposure),
    )
    res = model.fit(maxiter=200)
    return res, pipe


def predict_tweedie(res, pipe, df: pd.DataFrame) -> np.ndarray:
    import statsmodels.api as sm

    X = pipe.transform(add_engineered(df))
    Xc = sm.add_constant(np.asarray(X), has_constant="add")
    exposure = df["exposure_yrs"].clip(lower=1e-3).values
    return res.predict(Xc, offset=np.log(exposure))


def fit_lgbm_frequency(train: pd.DataFrame, val: pd.DataFrame) -> lgb.Booster:
    Xt = to_lgbm_matrix(train)
    Xv = to_lgbm_matrix(val)
    yt = train["claims_count"].values
    yv = val["claims_count"].values
    init_t = np.log(train["exposure_yrs"].clip(lower=1e-3).values)
    init_v = np.log(val["exposure_yrs"].clip(lower=1e-3).values)
    dt = lgb.Dataset(Xt, label=yt, init_score=init_t)
    dv = lgb.Dataset(Xv, label=yv, init_score=init_v, reference=dt)
    params = dict(
        objective="poisson",
        metric="poisson",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=80,
        verbose=-1,
    )
    return lgb.train(
        params, dt, num_boost_round=500,
        valid_sets=[dv], callbacks=[lgb.early_stopping(20, verbose=False)],
    )


def fit_lgbm_severity(train: pd.DataFrame, val: pd.DataFrame) -> lgb.Booster:
    """Severity model trained on positive-claim subset only."""
    tr = train[train["claims_count"] > 0].copy()
    va = val[val["claims_count"] > 0].copy()
    tr["per_claim"] = tr["total_claim_amt"] / tr["claims_count"]
    va["per_claim"] = va["total_claim_amt"] / va["claims_count"]
    Xt = to_lgbm_matrix(tr); Xv = to_lgbm_matrix(va)
    yt = tr["per_claim"].values; yv = va["per_claim"].values
    dt = lgb.Dataset(Xt, label=yt)
    dv = lgb.Dataset(Xv, label=yv, reference=dt)
    params = dict(
        objective="gamma",
        metric="gamma_deviance",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=120,
        verbose=-1,
    )
    return lgb.train(
        params, dt, num_boost_round=500,
        valid_sets=[dv], callbacks=[lgb.early_stopping(20, verbose=False)],
    )


def fit_lgbm_quantile(train: pd.DataFrame, val: pd.DataFrame, alpha: float = 0.95) -> lgb.Booster:
    Xt = to_lgbm_matrix(train); Xv = to_lgbm_matrix(val)
    yt = train["total_claim_amt"].values; yv = val["total_claim_amt"].values
    dt = lgb.Dataset(Xt, label=yt)
    dv = lgb.Dataset(Xv, label=yv, reference=dt)
    params = dict(
        objective="quantile",
        alpha=alpha,
        metric="quantile",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=80,
        verbose=-1,
    )
    return lgb.train(
        params, dt, num_boost_round=500,
        valid_sets=[dv], callbacks=[lgb.early_stopping(20, verbose=False)],
    )


def save_artifact(art: PricingArtifact, name: str = "pricing_artifact.pkl") -> Path:
    path = MODEL_DIR / name
    joblib.dump(art, path)
    return path


def load_artifact(name: str = "pricing_artifact.pkl") -> PricingArtifact:
    return joblib.load(MODEL_DIR / name)
