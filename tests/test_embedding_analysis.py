"""Offline embedding analysis artifacts and similarity API."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.services.embedding_analysis import analysis_available, analysis_status  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_analysis_artifacts_present_when_built():
    settings = get_settings()
    if not analysis_available(settings):
        pytest.skip("analysis artifacts not built yet")
    st = analysis_status(settings)
    assert st["available"] is True
    assert st["selected_k"] in {8, 12, 16}
    assert st["sample_count"] > 1000


def test_similar_galapagos_real_history(client):
    settings = get_settings()
    if not analysis_available(settings):
        pytest.skip("analysis artifacts not built yet")
    # Use a point known to exist in Galapagos part_00000 from prior verification.
    res = client.get(
        "/api/analysis/similar",
        params={
            "product_id": "Galapagos::Galapagos_T128_shard_0001",
            "point_id": 1765,
            "scope": "all",
            "k": 5,
            "include_series": True,
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["query"]["product_id"].startswith("Galapagos")
    assert len(data["neighbors"]) >= 1
    assert "cosine_similarity" in data["neighbors"][0]
    assert "caveat" in data
    # At least one neighbor should carry a real series or an explicit error.
    assert any(
        n.get("series_preview") or n.get("series_error") or n.get("descriptors")
        for n in data["neighbors"]
    )


def test_clusters_endpoint(client):
    if not analysis_available():
        pytest.skip("analysis artifacts not built yet")
    res = client.get("/api/analysis/clusters")
    assert res.status_code == 200
    body = res.json()
    assert body["selected_k"] >= 2
    assert len(body["clusters"]) == body["selected_k"]
