"""API and catalog tests against derived products from real footprints."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.services.catalog import clear_catalog_cache  # noqa: E402


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    if not settings.catalog_path.is_file():
        pytest.skip("catalog.json missing; run pipelines/build_catalog.py first")
    clear_catalog_cache()
    return TestClient(app)


def test_health(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["catalog_ready"] is True


def test_summary_eight_corpora(client: TestClient):
    r = client.get("/api/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["total_products"] >= 1600
    ids = {c["corpus_id"] for c in body["corpora"]}
    assert ids == {
        "Urban",
        "Delta",
        "Snow",
        "Galapagos",
        "Ganzi_Yushu",
        "Arabia_Yemen_Oman",
        "COMET_AHB",
        "EGMS",
    }
    # Downstream / FLATSIM must not appear as training corpora
    assert "Chile FLATSIM" not in ids


def test_footprints_filter(client: TestClient):
    r = client.get("/api/coverage/footprints", params={"corpus_id": "Snow"})
    assert r.status_code == 200
    feats = r.json()["features"]
    assert feats
    assert all(f["properties"]["corpus_id"] == "Snow" for f in feats)


def test_timeseries_endpoint(client: TestClient):
    settings = get_settings()
    if not settings.sample_points_path.is_file():
        pytest.skip("sample points missing")
    import json

    gj = json.loads(settings.sample_points_path.read_text())
    props = gj["features"][0]["properties"]
    r = client.get(
        "/api/timeseries",
        params={"product_id": props["product_id"], "point_id": props["point_id"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["point_id"] == props["point_id"]
    assert len(body["series"]) == body["n_epochs"]
    assert body["longitude"] == pytest.approx(gj["features"][0]["geometry"]["coordinates"][0], abs=1e-5)
