"""Pydantic response models for the Explorer API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class CorpusInfo(BaseModel):
    corpus_id: str
    display_domain: str
    color: str
    native_unit_default: str
    unit_evidence: str
    product_count: int = 0
    source_points: int = 0
    arc_inventory_products: Optional[int] = None
    exported_embedding_rows: Optional[int] = None
    embedding_products_complete: Optional[int] = None


class CountBreakdown(BaseModel):
    """Distinguish ARC inventory, local catalog, map samples, and embeddings."""

    arc_inventory_products: Optional[int] = None
    arc_eligible_measurement_points: Optional[int] = None
    local_catalog_products: int
    local_source_points: int
    local_products_on_disk: int
    map_sample_points: int = 0
    embedding_products_complete: Optional[int] = None
    embedding_rows_total: Optional[int] = None
    embedding_archive_products: Optional[int] = None
    embedding_archive_rows: Optional[int] = None
    embedding_status: str = "not_staged_locally"
    embedding_audit_snapshot: Optional[Dict[str, Any]] = None
    product_count_delta_local_minus_arc: Optional[int] = None
    corpus_count_differences: List[str] = Field(default_factory=list)


class ProductMeta(BaseModel):
    product_id: str
    corpus_id: str
    display_domain: str
    dataset: str
    display_name: Optional[str] = None
    group_id: Optional[str] = None
    group_label: Optional[str] = None
    place_name: Optional[str] = None
    shard_index: Optional[int] = None
    shard_count: Optional[int] = None
    source_id: Optional[str] = None
    source_file: Optional[str] = None
    source_exists: bool = False
    n_points: int

    n_epochs: Optional[int] = None
    center_lon: float
    center_lat: float
    min_lon: Optional[float] = None
    max_lon: Optional[float] = None
    min_lat: Optional[float] = None
    max_lat: Optional[float] = None
    width_deg: Optional[float] = None
    height_deg: Optional[float] = None
    first_acquisition: Optional[str] = None
    last_acquisition: Optional[str] = None
    displacement_orientation: Optional[str] = None
    native_unit: Optional[str] = None
    unit_evidence: Optional[str] = None
    embedding_status: Literal["absent", "complete", "partial", "unknown"] = "unknown"
    exported_rows: Optional[int] = None
    embedding_source_product: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    color: Optional[str] = None


class CatalogSummary(BaseModel):
    generated_at: str
    data_root: Optional[str] = None
    embeddings_root: Optional[str] = None
    footprints_source: str
    total_products: int
    total_source_points: int
    products_with_source_file: int
    embedding_products_complete: int
    embedding_rows_total: Optional[int]
    counts: Optional[CountBreakdown] = None
    corpora: List[CorpusInfo]
    notes: List[str] = Field(default_factory=list)
    demo_mode: bool = False


class CatalogResponse(BaseModel):
    summary: CatalogSummary
    products: List[ProductMeta]


class TimeSeriesPoint(BaseModel):
    date: str
    days_since_epoch: int
    displacement: Optional[float]
    in_embedding_window: bool = False


class TimeSeriesResponse(BaseModel):
    product_id: str
    corpus_id: str
    display_domain: str
    source_file: str
    point_id: int
    longitude: float
    latitude: float
    orientation: str
    native_unit: str
    unit_evidence: str
    display_unit: str
    display_scale_from_native: float
    reference_mode: Literal["raw", "first_finite"]
    n_epochs: int
    n_finite: int
    first_acquisition: Optional[str]
    last_acquisition: Optional[str]
    embedding_window: Optional[Dict[str, Any]] = None
    series: List[TimeSeriesPoint]
    notes: List[str] = Field(default_factory=list)


class SamplePointProperties(BaseModel):
    product_id: str
    corpus_id: str
    display_domain: str
    point_id: int
    color: str
    native_unit: Optional[str] = None
