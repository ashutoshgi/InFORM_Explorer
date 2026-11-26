"""Point-level displacement time-series endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from ..config import get_settings
from ..schemas.models import TimeSeriesResponse
from ..services.catalog import load_catalog
from ..services.embeddings import load_embedding_index, load_manifest, product_entry
from ..services.netcdf_reader import read_point_series

router = APIRouter(tags=["timeseries"])


@router.get("/timeseries", response_model=TimeSeriesResponse)
def timeseries(
    product_id: str = Query(..., description="Catalog product_id"),
    point_id: int = Query(..., ge=0),
    reference_mode: Literal["raw", "first_finite"] = Query(default="raw"),
    display_unit: Optional[str] = Query(
        default=None,
        description="Optional plot-only unit conversion: cm or mm",
    ),
) -> TimeSeriesResponse:
    settings = get_settings()
    try:
        store = load_catalog()
        product = store.get(product_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown product_id: {product_id}") from exc

    source = Path(product.source_file)
    if not source.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Source NetCDF not found on disk: {source}",
        )

    embedding_window = None
    # Prefer derived embedding index (handles local Data/ ≠ ARC path layout).
    index = load_embedding_index(settings)
    entry = product_entry(index, product.product_id) if index else None
    if entry and entry.get("manifest_path"):
        man = load_manifest(Path(entry["manifest_path"]))
        embedding_window = {
            "date_start": man.get("date_start") or entry.get("date_start"),
            "date_end": man.get("date_end") or entry.get("date_end"),
            "window_epochs": man.get("window_epochs"),
            "temporal_policy": man.get("temporal_policy"),
            "checkpoint_sha256": man.get("checkpoint_sha256") or entry.get("checkpoint_sha256"),
            "exported_rows": man.get("exported_rows") or entry.get("exported_rows"),
            "source_product": man.get("source_product") or entry.get("source_product"),
            "manifest_path": entry.get("manifest_path"),
        }
    elif product.date_start and product.date_end:
        embedding_window = {
            "date_start": product.date_start,
            "date_end": product.date_end,
            "exported_rows": product.exported_rows,
            "source_product": product.embedding_source_product,
        }

    try:
        payload = read_point_series(
            source,
            point_id,
            corpus_id=product.corpus_id,
            reference_mode=reference_mode,
            display_unit=display_unit,
            embedding_window=embedding_window,
        )
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface read errors to client
        raise HTTPException(status_code=500, detail=f"Failed to read time series: {exc}") from exc

    payload.pop("source_file", None)
    return TimeSeriesResponse(
        product_id=product.product_id,
        corpus_id=product.corpus_id,
        display_domain=product.display_domain,
        source_file=str(source),
        **payload,
    )
