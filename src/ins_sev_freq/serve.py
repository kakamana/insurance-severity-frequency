"""Quote inference: composes Tweedie GLM, LGBM freq, LGBM sev, LGBM q95."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import models


@lru_cache(maxsize=1)
def _load() -> models.PricingArtifact:
    return models.load_artifact()


def quote(payload: dict) -> dict:
    art = _load()
    df = pd.DataFrame([payload])

    # Tweedie one-shot
    pp_tweedie = float(models.predict_tweedie(art.glm, art.glm_pipeline, df)[0])

    # LGBM freq * sev composite
    from .features import to_lgbm_matrix
    X = to_lgbm_matrix(df)
    log_exposure = np.log(max(float(df["exposure_yrs"].iloc[0]), 1e-3))
    freq = float(np.exp(art.freq.predict(X)[0] + log_exposure))
    sev = float(art.sev.predict(X)[0])
    pp_composite = freq * sev

    # p95
    p95 = float(art.q95.predict(X)[0])

    return dict(
        expected_loss=round(pp_composite, 2),
        expected_loss_glm=round(pp_tweedie, 2),
        freq=round(freq, 4),
        severity=round(sev, 2),
        p95=round(max(p95, 0.0), 2),
    )
