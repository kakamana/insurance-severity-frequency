"""Feature engineering for the motor-insurance pricing pipeline.

We build two adjacent matrices:
  - GLM-shaped: numeric scaled + one-hot region. Used by the Tweedie GLM.
  - LGBM-shaped: numeric raw + label-encoded region. Used by LightGBM.

`driver_gender` is collected for EDA but excluded from both modelling matrices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["vehicle_age", "driver_age"]
CATEGORICAL_FEATURES = ["region"]
LGBM_FEATURES = ["vehicle_age", "driver_age", "region_code"]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["young_driver"] = (out["driver_age"] < 25).astype(int)
    out["senior_driver"] = (out["driver_age"] >= 65).astype(int)
    out["old_vehicle"] = (out["vehicle_age"] >= 8).astype(int)
    return out


def build_glm_pipeline() -> Pipeline:
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES + ["young_driver", "senior_driver", "old_vehicle"]),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("pre", pre)])


REGION_CODES = {r: i for i, r in enumerate(
    ["Abu Dhabi", "Dubai", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"]
)}


def to_lgbm_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = add_engineered(df)
    out["region_code"] = out["region"].map(REGION_CODES).fillna(-1).astype(int)
    cols = LGBM_FEATURES + ["young_driver", "senior_driver", "old_vehicle"]
    return out[cols].copy()
