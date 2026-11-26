"""Embedding archive status, PCA layers, and lazy geographic samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..services.catalog import load_geojson
from ..services.embeddings import (
    load_embedding_index,
    load_pca_model,
    lookup_point_embedding,
    sample_embeddings_in_bbox,
    summarize_embeddings_root,
)

router = APIRouter(tags=["embeddings"])


@router.get("/embeddings/status")
def embeddings_status() -> Dict[str, Any]:
    settings = get_settings()
    live = summarize_embeddings_root(settings.embeddings_root)
    index = load_embedding_index(settings)
    pca = load_pca_model(settings)
    return {
        "archive": live,
        "index": {
            "available": index is not None,
            "catalog_products_matched": (index or {}).get("catalog_products_matched"),
            "catalog_products_total": (index or {}).get("catalog_products_total"),
            "archive_only_products": len((index or {}).get("archive_only_products") or []),
            "path": str(settings.embedding_index_path) if settings.embedding_index_path.is_file() else None,
        },
        "pca": {
            "available": pca is not None,
            "sample_count": pca.sample_count if pca else None,
            "explained_variance_ratio": (
                [float(x) for x in pca.explained_variance_ratio.tolist()] if pca else None
            ),
            "path": str(settings.embedding_pca_path) if settings.embedding_pca_path.is_file() else None,
        },
        "layers": {
            "grid_1deg": settings.embedding_grid_coarse_path.is_file(),
            "grid_0p25deg": settings.embedding_grid_fine_path.is_file(),
            "product_means": settings.embedding_product_pca_path.is_file(),
            "point_samples": settings.embedding_samples_path.is_file(),
        },
    }


@router.get("/embeddings/grid")
def embedding_grid(
    resolution: str = Query(default="1deg", pattern="^(1deg|0p25deg)$"),
    corpus_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    path = (
        settings.embedding_grid_fine_path
        if resolution == "0p25deg"
        else settings.embedding_grid_coarse_path
    )
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Embedding grid missing at {path}. Run pipelines/build_embedding_viz.py",
        )
    gj = load_geojson(path)
    # Grid cells are spatial aggregates (no corpus filter on cell properties).
    _ = corpus_id
    return gj


@router.get("/embeddings/product-means")
def embedding_product_means(
    corpus_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.embedding_product_pca_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Product PCA layer missing at {path}. Run pipelines/build_embedding_viz.py",
        )
    gj = load_geojson(path)
    if corpus_id:
        feats = [
            f
            for f in gj.get("features", [])
            if f.get("properties", {}).get("corpus_id") == corpus_id
        ]
        gj = {"type": "FeatureCollection", "features": feats}
    return gj


@router.get("/embeddings/samples")
def embedding_samples(
    west: float = Query(..., description="BBox west"),
    south: float = Query(...),
    east: float = Query(...),
    north: float = Query(...),
    product_id: Optional[str] = Query(default=None),
    corpus_id: Optional[str] = Query(default=None),
    limit: int = Query(default=2500, ge=1, le=8000),
) -> Dict[str, Any]:
    if east < west or north < south:
        raise HTTPException(status_code=400, detail="Invalid bbox ordering")
    # Guard against accidental global full dump.
    area = max(0.0, (east - west) * (north - south))
    if area > 400 and not product_id:
        raise HTTPException(
            status_code=400,
            detail="BBox too large for point samples without product_id (zoom in or select a product).",
        )
    return sample_embeddings_in_bbox(
        west=west,
        south=south,
        east=east,
        north=north,
        product_id=product_id,
        corpus_id=corpus_id,
        limit=limit,
    )


@router.get("/embeddings/point")
def embedding_point(
    product_id: str = Query(...),
    point_id: int = Query(...),
    include_vector: bool = Query(default=False),
) -> Dict[str, Any]:
    row = lookup_point_embedding(product_id, point_id, include_vector=include_vector)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No embedding row for product={product_id} point_id={point_id}",
        )
    # Never return giant payloads unless requested; vector is 128 floats when include_vector.
    return row


@router.get("/embeddings/reconcile")
def embedding_reconcile() -> Dict[str, Any]:
    """Compare local archive manifests to ARC audit expectations and catalog join."""
    settings = get_settings()
    live = summarize_embeddings_root(settings.embeddings_root)
    index = load_embedding_index(settings) or {}
    expected_products = 1661
    expected_rows = 574_664_482
    return {
        "expected_arc_audit": {
            "products": expected_products,
            "float16_embeddings": expected_rows,
        },
        "local_archive": {
            "manifest_count": live.get("manifest_count"),
            "exported_rows_sum": live.get("exported_rows_sum"),
            "products_delta": (live.get("manifest_count") or 0) - expected_products,
            "rows_delta": (live.get("exported_rows_sum") or 0) - expected_rows,
            "root": live.get("root"),
        },
        "catalog_join": {
            "matched": index.get("catalog_products_matched"),
            "catalog_total": index.get("catalog_products_total"),
            "unmatched": index.get("catalog_unmatched"),
            "archive_only_count": len(index.get("archive_only_products") or []),
            "archive_only_sample": (index.get("archive_only_products") or [])[:10],
        },
        "data_root": str(settings.data_root),
        "note": (
            "Local Data/ directory names may differ from ARC source_product paths; "
            "join uses dataset stem matching. Archive is referenced in place (no copy)."
        ),
    }
