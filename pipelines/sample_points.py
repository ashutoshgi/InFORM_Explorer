#!/usr/bin/env python3
"""Deterministically sample map points from representative local NetCDF products.

Writes GeoJSON to DERIVED_DIR only. Does not modify source archives.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.services.catalog import load_catalog, clear_catalog_cache  # noqa: E402
from app.services.netcdf_reader import (  # noqa: E402
    inspect_product,
    read_point_coordinates,
    resolve_native_unit,
    sample_point_ids,
)

# Prefer smaller / diverse products for the Phase-1 inspector layer.
DEFAULT_TARGETS = [
    "Snow::ASC_P50_F187",
    "COMET_AHB::001A_04784_201818_shard_0001",
    "Galapagos::Galapagos_T128_shard_0001",
    "EGMS::signature_00210ad9008d8177__egms_00210ad9008d8177_shard_0001",
    "Urban::Dominica",
    "Delta::Grijalva_ASC_54_55",
    "Ganzi_Yushu::T004D_shard_0001",
    "Arabia_Yemen_Oman::AqabaSenAT014_shard_0001",
]


def _pick_products(store, product_ids: List[str] | None, per_corpus: int) -> List[Any]:
    if product_ids:
        out = []
        for pid in product_ids:
            try:
                out.append(store.get(pid))
            except KeyError:
                print(f"WARNING: product not in catalog: {pid}")
        return out

    # Auto-pick: prefer DEFAULT_TARGETS that exist, else smallest existing per corpus
    selected = []
    for pid in DEFAULT_TARGETS:
        try:
            p = store.get(pid)
            if p.source_exists:
                selected.append(p)
        except KeyError:
            continue

    have = {p.corpus_id for p in selected}
    by_corpus: Dict[str, List[Any]] = {}
    for p in store.products:
        if p.source_exists:
            by_corpus.setdefault(p.corpus_id, []).append(p)
    for cid, items in by_corpus.items():
        if cid in have and sum(1 for p in selected if p.corpus_id == cid) >= per_corpus:
            continue
        items_sorted = sorted(items, key=lambda x: x.n_points or 10**18)
        for p in items_sorted[:per_corpus]:
            if p.product_id not in {s.product_id for s in selected}:
                selected.append(p)
                if sum(1 for x in selected if x.corpus_id == cid) >= per_corpus:
                    break
    return selected


def run(
    product_ids: List[str] | None = None,
    points_per_product: int | None = None,
    seed: int | None = None,
    per_corpus: int = 1,
) -> Path:
    settings = get_settings()
    clear_catalog_cache()
    store = load_catalog(settings)
    k = points_per_product or settings.sample_points_per_product
    seed = settings.sample_seed if seed is None else seed

    selected = _pick_products(store, product_ids, per_corpus=per_corpus)
    if not selected:
        raise RuntimeError("No source-existing products available for sampling")

    features: List[Dict[str, Any]] = []
    report: List[Dict[str, Any]] = []

    for i, product in enumerate(selected):
        path = Path(product.source_file)
        print(f"Sampling {product.product_id} from {path.name} ...")
        meta = inspect_product(path)
        native_unit, evidence = resolve_native_unit(product.corpus_id, meta)
        ids = sample_point_ids(meta["n_points"], k, seed + i)
        lons, lats = read_point_coordinates(path, ids)
        for pid, lon, lat in zip(ids.tolist(), lons.tolist(), lats.tolist()):
            if not (lon == lon and lat == lat):  # NaN check
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                    "properties": {
                        "product_id": product.product_id,
                        "corpus_id": product.corpus_id,
                        "display_domain": product.display_domain,
                        "dataset": product.dataset,
                        "point_id": int(pid),
                        "color": product.color,
                        "native_unit": native_unit,
                        "orientation": meta["orientation"],
                        "first_acquisition": meta["first_acquisition"],
                        "last_acquisition": meta["last_acquisition"],
                    },
                }
            )
        report.append(
            {
                "product_id": product.product_id,
                "source_file": str(path),
                "orientation": meta["orientation"],
                "n_points_source": meta["n_points"],
                "n_epochs": meta["n_epochs"],
                "sampled": len(ids),
                "native_unit": native_unit,
                "unit_evidence": evidence,
                "first_acquisition": meta["first_acquisition"],
                "last_acquisition": meta["last_acquisition"],
            }
        )

        # Enrich catalog product fields in a sidecar for transparency
        # (catalog.json remains authoritative until rebuild; we still print enrichment)

    out = {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "seed": seed,
            "points_per_product": k,
            "products": report,
            "note": (
                "Deterministic geographic sample for interactive inspection. "
                "Not a complete archive dump."
            ),
        },
    }
    settings.derived_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.sample_points_path
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    report_path = settings.derived_dir / "sample_points_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {out_path} ({len(features)} points from {len(selected)} products)")
    print(f"Wrote {report_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--product-id", action="append", dest="product_ids", default=None)
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--per-corpus", type=int, default=1)
    args = ap.parse_args()
    run(
        product_ids=args.product_ids,
        points_per_product=args.points,
        seed=args.seed,
        per_corpus=args.per_corpus,
    )


if __name__ == "__main__":
    main()
