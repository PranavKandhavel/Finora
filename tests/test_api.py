import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from frontend.server import app  # noqa: E402

client = TestClient(app)


def test_health_and_data():
    assert client.get("/api/health").json() == {"status": "ok"}
    data = client.get("/api/data").json()
    assert "results_table" in data and "trajectories_test" in data


def test_simulation_runs_on_the_504_test_days():
    r = client.post("/api/simulate", json={"strategy": "equal_weight", "rebalance_interval": 1})
    assert r.status_code == 200
    body = r.json()
    assert len(body["dates"]) == 504 and len(body["portfolio_value"]) == 504
    assert "not the trained" in body["note"]


@pytest.mark.parametrize("payload", [
    {"rebalance_interval": 0},
    {"initial_capital": 0},
    {"lookback": -5},
    {"alpha": 50},
    {"transaction_cost_bps": -1},
    {"strategy": "ppo_gat_enhanced"},
    {"sector_tilts": {"Technology": -1}},
    {"sector_tilts": {s: 0 for s in ["Technology", "Financials", "Energy", "Utilities", "Real Estate"]}},
])
def test_invalid_simulation_inputs_return_422(payload):
    assert client.post("/api/simulate", json=payload).status_code == 422


def test_source_files_are_not_served():
    for path in ["/server.py", "/..%2Fserver.py", "/%2E%2E/%2E%2E/README.md"]:
        r = client.get(path)
        assert "FastAPI" not in r.text and "Finora:" not in r.text[:200]
