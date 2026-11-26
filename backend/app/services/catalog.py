"""Catalog loading and in-memory query helpers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import Settings, get_settings
from ..schemas.models import CatalogResponse, CatalogSummary, CorpusInfo, ProductMeta


class CatalogStore:
    def __init__(self, data: Dict[str, Any]):
        self.raw = data
        self.summary = CatalogSummary.model_validate(data["summary"])
        self.products = [ProductMeta.model_validate(p) for p in data["products"]]
        self.by_id = {p.product_id: p for p in self.products}

    def filter_products(
        self,
        *,
        corpus_id: Optional[str] = None,
        q: Optional[str] = None,
        source_exists: Optional[bool] = None,
    ) -> List[ProductMeta]:
        items = self.products
        if corpus_id:
            items = [p for p in items if p.corpus_id == corpus_id]
        if source_exists is not None:
            items = [p for p in items if p.source_exists is source_exists]
        if q:
            ql = q.lower()
            items = [
                p
                for p in items
                if ql in p.dataset.lower()
                or ql in p.product_id.lower()
                or ql in p.source_file.lower()
                or ql in p.display_domain.lower()
            ]
        return items

    def get(self, product_id: str) -> ProductMeta:
        if product_id not in self.by_id:
            raise KeyError(product_id)
        return self.by_id[product_id]


@lru_cache
def _load_catalog_cached(path: str) -> CatalogStore:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return CatalogStore(data)


def clear_catalog_cache() -> None:
    _load_catalog_cached.cache_clear()


def load_catalog(settings: Settings | None = None) -> CatalogStore:
    settings = settings or get_settings()
    path = settings.catalog_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Catalog not found at {path}. Run: python pipelines/build_catalog.py"
        )
    return _load_catalog_cached(str(path.resolve()))


def as_response(store: CatalogStore, products: List[ProductMeta] | None = None) -> CatalogResponse:
    return CatalogResponse(summary=store.summary, products=products if products is not None else store.products)


def load_geojson(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
