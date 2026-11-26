"""Catalog and coverage endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..schemas.models import CatalogResponse, CatalogSummary, ProductMeta
from ..services.catalog import as_response, load_catalog, load_geojson
router = APIRouter(tags=["catalog"])


@router.get("/health")
def health() -> Dict[str, Any]:
    settings = get_settings()
    catalog_ok = settings.catalog_path.is_file()
    return {
        "status": "ok",
        "catalog_ready": catalog_ok,
        "data_root": str(settings.data_root),
        "embeddings_root": str(settings.embeddings_root) if settings.embeddings_root else None,
        "derived_dir": str(settings.derived_dir),
    }


@router.get("/summary", response_model=CatalogSummary)
def summary() -> CatalogSummary:
    try:
        store = load_catalog()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return store.summary


@router.get("/corpora")
def corpora() -> List[Dict[str, Any]]:
    try:
        store = load_catalog()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return [c.model_dump() for c in store.summary.corpora]


@router.get("/catalog", response_model=CatalogResponse)
def catalog(
    corpus_id: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None, description="Search dataset / path"),
    source_exists: Optional[bool] = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=20000),
) -> CatalogResponse:
    try:
        store = load_catalog()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    products = store.filter_products(corpus_id=corpus_id, q=q, source_exists=source_exists)
    return as_response(store, products[:limit])


@router.get("/products/{product_id}", response_model=ProductMeta)
def product(product_id: str) -> ProductMeta:
    try:
        store = load_catalog()
        return store.get(product_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown product_id: {product_id}") from exc


@router.get("/coverage/footprints")
def footprints(
    corpus_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.footprints_derived_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Derived footprints missing at {path}. Run pipelines/build_catalog.py",
        )
    gj = load_geojson(path)
    if corpus_id:
        feats = [f for f in gj.get("features", []) if f.get("properties", {}).get("corpus_id") == corpus_id]
        gj = {"type": "FeatureCollection", "features": feats}
    return gj


@router.get("/coverage/points")
def sample_points(
    corpus_id: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=50000),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.sample_points_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Sample points missing at {path}. Run pipelines/sample_points.py",
        )
    gj = load_geojson(path)
    feats = gj.get("features", [])
    if corpus_id:
        feats = [f for f in feats if f.get("properties", {}).get("corpus_id") == corpus_id]
    if product_id:
        feats = [f for f in feats if f.get("properties", {}).get("product_id") == product_id]
    return {"type": "FeatureCollection", "features": feats[:limit]}


@router.get("/coverage/centers")
def product_centers(
    corpus_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.centers_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Product centers missing at {path}. Run pipelines/build_catalog.py",
        )
    gj = load_geojson(path)
    if corpus_id:
        feats = [f for f in gj.get("features", []) if f.get("properties", {}).get("corpus_id") == corpus_id]
        gj = {"type": "FeatureCollection", "features": feats}
    return gj


@router.get("/coverage/domains")
def domain_aggregates(
    corpus_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.domain_aggregates_path
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Domain aggregates missing at {path}. Run pipelines/build_catalog.py",
        )
    gj = load_geojson(path)
    if corpus_id:
        feats = [f for f in gj.get("features", []) if f.get("properties", {}).get("corpus_id") == corpus_id]
        gj = {"type": "FeatureCollection", "features": feats}
    return gj

