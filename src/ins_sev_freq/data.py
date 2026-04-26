"""Synthetic UAE motor-insurance book.

Generates 30,000 policies whose total claim amount is Tweedie-distributed
(mass at zero plus a skewed positive Gamma tail).

Run as a module:
    python -m ins_sev_freq.data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

REGIONS = ["Abu Dhabi", "Dubai", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"]
REGION_P = [0.30, 0.35, 0.15, 0.07, 0.06, 0.04, 0.03]
# Region risk multiplier on Poisson lambda
REGION_RISK = {
    "Abu Dhabi": 0.95, "Dubai": 1.10, "Sharjah": 1.05, "Ajman": 1.00,
    "Ras Al Khaimah": 0.95, "Fujairah": 0.90, "Umm Al Quwain": 0.92,
}


def _claim_lambda(driver_age: np.ndarray, vehicle_age: np.ndarray, region_risk: np.ndarray) -> np.ndarray:
    """Per-policy-year claim rate as a function of driver age, vehicle age, region."""
    young = (driver_age < 25).astype(float)
    senior = (driver_age >= 65).astype(float)
    base = 0.10 + 0.10 * young + 0.05 * senior
    base += 0.012 * np.maximum(0, vehicle_age - 5)        # older cars claim more
    return base * region_risk


def _severity_mu(driver_age: np.ndarray, vehicle_age: np.ndarray, region_risk: np.ndarray) -> np.ndarray:
    """Per-claim mean severity (AED)."""
    base = 8000.0
    base = base * (1.0 + 0.20 * (driver_age < 25).astype(float))
    base = base * (1.0 + 0.015 * np.maximum(0, vehicle_age - 8))
    base = base * region_risk
    return base


def generate_policies(n: int = 30_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    region = rng.choice(REGIONS, size=n, p=REGION_P)
    region_risk = np.array([REGION_RISK[r] for r in region])

    driver_age = rng.integers(low=18, high=80, size=n)
    driver_gender = rng.choice(["M", "F"], size=n, p=[0.65, 0.35])
    vehicle_age = np.clip(rng.poisson(lam=4.0, size=n), 0, 25)
    exposure_yrs = np.clip(
        rng.choice([1.0, 1.0, 1.0, 0.5, 0.25, 0.75], size=n, p=[0.65, 0.10, 0.10, 0.06, 0.05, 0.04]),
        0.05, 1.0,
    )

    lam = _claim_lambda(driver_age, vehicle_age, region_risk) * exposure_yrs
    claims_count = rng.poisson(lam=lam, size=n)

    sev_mu = _severity_mu(driver_age, vehicle_age, region_risk)
    # per-claim Gamma severities; total = sum
    total = np.zeros(n)
    for i in range(n):
        k = int(claims_count[i])
        if k == 0:
            continue
        shape = 2.0
        scale = sev_mu[i] / shape
        total[i] = float(rng.gamma(shape=shape, scale=scale, size=k).sum())

    df = pd.DataFrame({
        "policy_id": [f"P-{i:06d}" for i in range(n)],
        "exposure_yrs": np.round(exposure_yrs, 3),
        "vehicle_age": vehicle_age.astype(int),
        "region": region,
        "driver_age": driver_age.astype(int),
        "driver_gender": driver_gender,
        "claims_count": claims_count.astype(int),
        "total_claim_amt": np.round(total, 2),
    })
    return df


def split_and_save(df: pd.DataFrame, seed: int = 42) -> dict[str, Path]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["__r"] = rng.uniform(size=len(df))
    df["__has"] = (df["claims_count"] > 0).astype(int)
    df = df.sort_values(["__has", "__r"]).reset_index(drop=True)

    train_idx, val_idx, test_idx = [], [], []
    for _, grp in df.groupby("__has"):
        n = len(grp)
        i_train = int(0.6 * n)
        i_val = int(0.8 * n)
        train_idx.extend(grp.index[:i_train])
        val_idx.extend(grp.index[i_train:i_val])
        test_idx.extend(grp.index[i_val:])

    df = df.drop(columns=["__r", "__has"])
    paths = {}
    paths["full"] = PROCESSED / "policies.parquet"
    df.to_parquet(paths["full"], index=False)
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        p = PROCESSED / f"policies_{name}.parquet"
        df.loc[idx].reset_index(drop=True).to_parquet(p, index=False)
        paths[name] = p
    return paths


def main() -> None:
    df = generate_policies()
    paths = split_and_save(df)
    print(f"wrote {len(df):,} rows -> {paths['full']}")
    for name in ("train", "val", "test"):
        n = len(pd.read_parquet(paths[name]))
        print(f"  {name}: {n:,} rows -> {paths[name]}")


if __name__ == "__main__":
    main()
