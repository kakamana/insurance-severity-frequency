from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

SAMPLE = dict(
    policy_id="P-DEMO", exposure_yrs=1.0, vehicle_age=6,
    region="Dubai", driver_age=32, driver_gender="M",
)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_quote():
    r = client.post("/quote", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["expected_loss"] >= 0
    assert body["p95"] >= 0
    assert body["severity"] >= 0


def test_data_generator_deterministic():
    from ins_sev_freq.data import generate_policies

    a = generate_policies(n=300, seed=42)
    b = generate_policies(n=300, seed=42)
    assert (a == b).all().all()


def test_tweedie_compound_property():
    """Synthetic data must have a meaningful share of zero-claim policies."""
    from ins_sev_freq.data import generate_policies

    df = generate_policies(n=2000, seed=7)
    zero_share = (df["claims_count"] == 0).mean()
    assert 0.5 < zero_share < 0.95
