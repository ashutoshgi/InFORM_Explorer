"""Embedding HDF5 schema checks — skipped unless EMBEDDINGS_ROOT is staged."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.services.embeddings import REQUIRED_DATASETS, summarize_embeddings_root, validate_part_schema  # noqa: E402


def test_embeddings_status_without_root():
    settings = get_settings()
    if settings.embeddings_root:
        pytest.skip("Embeddings root configured; status-without-root not applicable")
    summary = summarize_embeddings_root(None)
    assert summary["available"] is False


def test_embedding_parts_if_present():
    settings = get_settings()
    if not settings.embeddings_root or not Path(settings.embeddings_root).is_dir():
        pytest.skip("No local EMBEDDINGS_ROOT staged from ARC")
    parts = list(Path(settings.embeddings_root).rglob("part_*.h5"))
    assert parts, "Embeddings root exists but no part_*.h5 files found"
    info = validate_part_schema(parts[0])
    assert info["embedding_shape"][1] == 128
    assert info["embedding_dtype"] in {"float16", "float32"}
    for name in REQUIRED_DATASETS:
        assert name
