"""FastAPI service for the motor-insurance pricing pipeline.

Endpoints:
    GET  /health
    POST /quote   - return expected_loss, freq, severity, p95
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Insurance Severity & Frequency", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Quote produced by an actuarial model intended as a pricing aid. "
    "Final premium remains subject to underwriting review."
)


class Policy(BaseModel):
    policy_id: str = "P-DEMO"
    exposure_yrs: float = Field(default=1.0, ge=0.05, le=2.0)
    vehicle_age: int = Field(ge=0, le=40)
    region: Literal[
        "Abu Dhabi", "Dubai", "Sharjah", "Ajman",
        "Ras Al Khaimah", "Fujairah", "Umm Al Quwain",
    ]
    driver_age: int = Field(ge=18, le=85)
    driver_gender: Literal["M", "F"] = "M"


class Quote(BaseModel):
    policy_id: str
    expected_loss: float
    expected_loss_glm: float
    freq: float
    severity: float
    p95: float
    disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/quote", response_model=Quote)
def quote(p: Policy) -> Quote:
    try:
        from ins_sev_freq.serve import quote as _quote
        out = _quote(p.model_dump())
    except FileNotFoundError:
        # placeholder until artifact is trained
        base = 600.0 + 60.0 * max(0, p.vehicle_age - 5)
        if p.driver_age < 25:
            base *= 1.4
        elif p.driver_age >= 65:
            base *= 1.2
        base *= p.exposure_yrs
        out = dict(
            expected_loss=round(base, 2),
            expected_loss_glm=round(base * 1.05, 2),
            freq=round(0.10 + 0.04 * (p.driver_age < 25), 3),
            severity=round(base / max(0.10, 0.10 + 0.04 * (p.driver_age < 25)), 2),
            p95=round(base * 4.5, 2),
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return Quote(policy_id=p.policy_id, **out)
