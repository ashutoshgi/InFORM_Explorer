"""Embedding similarity, clusters, and unusualness endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..services.catalog import load_geojson
from ..services.embedding_analysis import (
    analysis_status,
    find_similar_points,
    get_cluster_summary,
    list_clusters,
)
from ..services.embeddings import load_embedding_index, product_entry
from ..services.netcdf_reader import read_point_series

router = APIRouter(tags=["analysis"])

Scope = Literal["same_product", "same_domain", "other_domains", "all"]


@router.get("/analysis/status")
def status() -> Dict[str, Any]:
    return analysis_status()


@router.get("/analysis/similar")
def similar(
    product_id: str = Query(...),
    point_id: int = Query(..., ge=0),
    scope: Scope = Query(default="all"),
    k: int = Query(default=8, ge=1, le=20),
    include_series: bool = Query(default=True),
) -> Dict[str, Any]:
    try:
        return find_similar_points(
            product_id=product_id,
            point_id=point_id,
            scope=scope,
            k=k,
            include_series=include_series,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Similarity query failed: {exc}") from exc


@router.get("/analysis/clusters")
def clusters() -> Dict[str, Any]:
    try:
        return list_clusters()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/analysis/clusters/{cluster_id}")
def cluster_detail(cluster_id: int) -> Dict[str, Any]:
    try:
        summary = get_cluster_summary(cluster_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown cluster_id: {cluster_id}") from exc

    # Attach full series for representatives (lazy)
    settings = get_settings()
    index = load_embedding_index(settings) or {}
    enriched = []
    for rep in summary.get("representatives") or []:
        item = dict(rep)
        entry = product_entry(index, rep["product_id"])
        if entry and entry.get("source_file"):
            try:
                payload = read_point_series(
                    Path(entry["source_file"]),
                    int(rep["point_id"]),
                    corpus_id=rep.get("corpus_id") or "",
                    reference_mode="first_finite",
                )
                item["series"] = payload.get("series")
                item["native_unit"] = payload.get("native_unit")
                item["n_finite"] = payload.get("n_finite")
                item["n_epochs"] = payload.get("n_epochs")
            except Exception as exc:  # noqa: BLE001
                item["series_error"] = str(exc)
        enriched.append(item)
    summary["representatives"] = enriched
    return summary


@router.get("/analysis/cluster-map")
def cluster_map(
    cluster_id: Optional[int] = Query(default=None),
    corpus_id: Optional[str] = Query(default=None),
    limit: int = Query(default=20000, ge=1, le=50000),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.cluster_map_path
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Missing {path}")
    gj = load_geojson(path)
    feats = gj.get("features") or []
    if cluster_id is not None:
        feats = [f for f in feats if f.get("properties", {}).get("cluster_id") == cluster_id]
    if corpus_id:
        feats = [f for f in feats if f.get("properties", {}).get("corpus_id") == corpus_id]
    return {"type": "FeatureCollection", "features": feats[:limit]}


@router.get("/analysis/unusual-map")
def unusual_map(
    corpus_id: Optional[str] = Query(default=None),
    min_percentile: float = Query(default=90.0, ge=0, le=100),
    limit: int = Query(default=2500, ge=1, le=10000),
) -> Dict[str, Any]:
    settings = get_settings()
    path = settings.unusual_map_path
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Missing {path}")
    gj = load_geojson(path)
    feats = []
    for f in gj.get("features") or []:
        props = f.get("properties") or {}
        if corpus_id and props.get("corpus_id") != corpus_id:
            continue
        if float(props.get("unusual_percentile") or 0) < min_percentile:
            continue
        feats.append(f)
        if len(feats) >= limit:
            break
    return {
        "type": "FeatureCollection",
        "features": feats,
        "meta": {
            "definition": (
                "Embedding unusualness = distance to assigned cluster centroid, "
                "percentile within-cluster on the analysis sample. Not hazard probability."
            ),
            "min_percentile": min_percentile,
            "returned": len(feats),
        },
    }


@router.get("/analysis/explain")
def explain() -> Dict[str, Any]:
    """Educational copy + pointers for the UI explain panel."""
    st = analysis_status()
    return {
        "title": "What is an InFORM embedding?",
        "summary": (
            "An InFORM embedding is a 128-number representation learned from an InSAR "
            "displacement history. Points with nearby embeddings have similar learned "
            "temporal representations. The Explorer lets you compare those representations "
            "with actual observations."
        ),
        "bullets": [
            "Embeddings come from the G2B/full checkpoint (128-D), exported as Float16 HDF5.",
            "Similarity uses cosine distance on a reusable nearest-neighbor index built from a balanced sample — not a scan of all 574M rows per click.",
            "Cluster IDs are numeric until inspected against real displacement histories.",
            "Unusualness is embedding-space distance to a cluster centroid (percentile), not confirmed deformation or hazard.",
        ],
        "analysis": st,
        "worked_example_hint": (
            "Select any map point, open Similar Points, and compare LOS histories across scopes."
        ),
    }
