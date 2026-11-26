#!/usr/bin/env python3
"""Build embedding index + globally consistent PCA visualization layers.

Read-only with respect to EMBEDDINGS_ROOT (does not copy or modify the 99 GB archive).
Writes only into DERIVED_DIR under InFORM_Explorer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import clear_settings_cache, get_settings  # noqa: E402
from app.services.catalog import clear_catalog_cache, load_catalog  # noqa: E402
from app.services.embeddings import (  # noqa: E402
    clear_embedding_caches,
    fit_pca,
    index_manifests_by_source,
    match_manifest_for_product,
    pca_to_rgb,
    project_pca,
    rgb_to_hex,
    stride_sample_part,
    summarize_embeddings_root,
)


def _cell_key(lon: float, lat: float, res: float) -> Tuple[int, int]:
    return (int(np.floor(lon / res)), int(np.floor(lat / res)))


def _cell_center(i: int, j: int, res: float) -> Tuple[float, float]:
    return ((i + 0.5) * res, (j + 0.5) * res)


def build(
    *,
    samples_per_product: int = 48,
    pca_target_samples: int = 80000,
    seed: int = 42,
) -> Dict[str, Any]:
    clear_settings_cache()
    settings = get_settings()
    if not settings.embeddings_root or not Path(settings.embeddings_root).is_dir():
        raise FileNotFoundError(
            "EMBEDDINGS_ROOT is unset or missing. Point it at "
            "Results/InFORM_Global_Embeddings_F16_v0.4 without copying the archive."
        )

    t0 = time.time()
    emb_root = Path(settings.embeddings_root)
    archive_summary = summarize_embeddings_root(emb_root)
    emb_by_source = index_manifests_by_source(emb_root)

    clear_catalog_cache()
    catalog = load_catalog(settings)

    products_index: Dict[str, Any] = {}
    matched = 0
    unmatched: List[str] = []

    for p in catalog.products:
        rel = None
        try:
            rel = str(Path(p.source_file).resolve().relative_to(Path(settings.data_root).resolve()))
        except Exception:
            rel = None
        man = match_manifest_for_product(
            emb_by_source,
            source_relpath=rel,
            dataset=p.dataset,
            source_file=p.source_file,
        )
        if not man:
            unmatched.append(p.product_id)
            continue
        matched += 1
        mpath = Path(man["_manifest_path"])
        products_index[p.product_id] = {
            "product_id": p.product_id,
            "corpus_id": p.corpus_id,
            "display_domain": p.display_domain,
            "dataset": p.dataset,
            "source_file": p.source_file,
            "source_product": man.get("source_product"),
            "manifest_path": str(mpath),
            "product_dir": str(mpath.parent),
            "exported_rows": int(man.get("exported_rows") or 0),
            "source_points": int(man.get("source_points") or p.n_points or 0),
            "date_start": man.get("date_start"),
            "date_end": man.get("date_end"),
            "checkpoint_sha256": man.get("checkpoint_sha256"),
            "embedding_dtype": man.get("embedding_dtype"),
            "embedding_dimension": man.get("embedding_dimension"),
            "parts": man.get("parts") or [],
            "center_lon": p.center_lon,
            "center_lat": p.center_lat,
            "color": p.color,
        }

    # Also record archive-only products (in manifests but not local catalog footprints).
    catalog_source_products = {v["source_product"] for v in products_index.values()}
    archive_only = []
    for src, man in emb_by_source.items():
        if src in catalog_source_products:
            continue
        archive_only.append(
            {
                "source_product": src,
                "corpus": man.get("corpus"),
                "exported_rows": int(man.get("exported_rows") or 0),
                "manifest_path": man.get("_manifest_path"),
            }
        )

    index_doc = {
        "schema": "inform-explorer-embedding-index-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embeddings_root": str(emb_root),
        "archive": archive_summary,
        "catalog_products_matched": matched,
        "catalog_products_total": len(catalog.products),
        "catalog_unmatched": unmatched,
        "archive_only_products": archive_only,
        "products": products_index,
    }
    settings.derived_dir.mkdir(parents=True, exist_ok=True)
    with settings.embedding_index_path.open("w", encoding="utf-8") as f:
        json.dump(index_doc, f, indent=2)

    # --- Stratified sampling for global PCA ---
    per_prod = max(8, min(samples_per_product, max(8, pca_target_samples // max(matched, 1))))
    emb_chunks: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    product_ids = sorted(products_index.keys())
    for i, pid in enumerate(product_ids):
        entry = products_index[pid]
        parts = entry.get("parts") or []
        if not parts:
            continue
        # Prefer first part; deterministic choice among parts for variety.
        part = parts[int(rng.integers(0, len(parts)))]
        part_path = Path(entry["product_dir"]) / part["file"]
        if not part_path.is_file():
            continue
        emb, pids, lons, lats, vfs = stride_sample_part(
            part_path, per_prod, seed=seed + i * 17
        )
        if emb.shape[0] == 0:
            continue
        emb_chunks.append(emb)
        for j in range(emb.shape[0]):
            meta_rows.append(
                {
                    "product_id": pid,
                    "corpus_id": entry["corpus_id"],
                    "display_domain": entry["display_domain"],
                    "point_id": int(pids[j]),
                    "lon": float(lons[j]),
                    "lat": float(lats[j]),
                    "valid_fraction": float(vfs[j]),
                }
            )
        if (i + 1) % 100 == 0:
            print(f"  sampled {i + 1}/{len(product_ids)} products …")

    if not emb_chunks:
        raise RuntimeError("No embedding samples collected — check HDF5 parts.")

    X = np.vstack(emb_chunks).astype(np.float32)
    print(f"PCA fit on {X.shape[0]:,} × {X.shape[1]} stratified samples")
    pca = fit_pca(X, n_components=3)
    pcs = project_pca(X.astype(np.float64), pca["mean"], pca["components"])
    pc_lo = np.percentile(pcs, 2, axis=0)
    pc_hi = np.percentile(pcs, 98, axis=0)
    rgb = pca_to_rgb(pcs, pc_lo, pc_hi)

    np.savez_compressed(
        settings.embedding_pca_path,
        mean=pca["mean"],
        components=pca["components"],
        explained_variance=pca["explained_variance"],
        explained_variance_ratio=pca["explained_variance_ratio"],
        pc_lo=pc_lo,
        pc_hi=pc_hi,
        sample_count=np.int64(X.shape[0]),
        seed=np.int64(seed),
        samples_per_product=np.int64(per_prod),
    )

    # --- Product mean PCA colors ---
    by_product: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(meta_rows):
        by_product[row["product_id"]].append(idx)

    product_features: List[Dict[str, Any]] = []
    for pid, idxs in by_product.items():
        entry = products_index[pid]
        mean_pc = pcs[idxs].mean(axis=0)
        mean_rgb = pca_to_rgb(mean_pc.reshape(1, -1), pc_lo, pc_hi)[0]
        product_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [entry["center_lon"], entry["center_lat"]],
                },
                "properties": {
                    "product_id": pid,
                    "corpus_id": entry["corpus_id"],
                    "display_domain": entry["display_domain"],
                    "dataset": entry["dataset"],
                    "exported_rows": entry["exported_rows"],
                    "n_sample": len(idxs),
                    "pc1": float(mean_pc[0]),
                    "pc2": float(mean_pc[1]),
                    "pc3": float(mean_pc[2]),
                    "pca_color": rgb_to_hex(mean_rgb),
                    "domain_color": entry.get("color"),
                },
            }
        )

    with settings.embedding_product_pca_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": product_features}, f)

    # --- Spatial grids ---
    def build_grid(res: float) -> Dict[str, Any]:
        buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, row in enumerate(meta_rows):
            buckets[_cell_key(row["lon"], row["lat"], res)].append(idx)
        feats = []
        for (ci, cj), idxs in buckets.items():
            clon, clat = _cell_center(ci, cj, res)
            mean_pc = pcs[idxs].mean(axis=0)
            mean_rgb = pca_to_rgb(mean_pc.reshape(1, -1), pc_lo, pc_hi)[0]
            half = res / 2.0
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [clon - half, clat - half],
                                [clon + half, clat - half],
                                [clon + half, clat + half],
                                [clon - half, clat + half],
                                [clon - half, clat - half],
                            ]
                        ],
                    },
                    "properties": {
                        "count": len(idxs),
                        "pc1": float(mean_pc[0]),
                        "pc2": float(mean_pc[1]),
                        "pc3": float(mean_pc[2]),
                        "pca_color": rgb_to_hex(mean_rgb),
                        "resolution_deg": res,
                    },
                }
            )
        return {"type": "FeatureCollection", "features": feats}

    grid_coarse = build_grid(1.0)
    grid_fine = build_grid(0.25)
    with settings.embedding_grid_coarse_path.open("w", encoding="utf-8") as f:
        json.dump(grid_coarse, f)
    with settings.embedding_grid_fine_path.open("w", encoding="utf-8") as f:
        json.dump(grid_fine, f)

    # --- Point samples for local zoom (same stratified set; capped properties) ---
    sample_features = []
    for idx, row in enumerate(meta_rows):
        sample_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [row["lon"], row["lat"]]},
                "properties": {
                    "product_id": row["product_id"],
                    "corpus_id": row["corpus_id"],
                    "display_domain": row["display_domain"],
                    "point_id": row["point_id"],
                    "valid_fraction": row["valid_fraction"],
                    "pc1": float(pcs[idx, 0]),
                    "pc2": float(pcs[idx, 1]),
                    "pc3": float(pcs[idx, 2]),
                    "pca_color": rgb_to_hex(rgb[idx]),
                },
            }
        )
    with settings.embedding_samples_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": sample_features}, f)

    clear_embedding_caches()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "archive_manifests": archive_summary.get("manifest_count"),
        "archive_exported_rows": archive_summary.get("exported_rows_sum"),
        "catalog_matched": matched,
        "catalog_unmatched": len(unmatched),
        "archive_only": len(archive_only),
        "pca_samples": int(X.shape[0]),
        "pca_explained_variance_ratio": [
            float(x) for x in pca["explained_variance_ratio"].tolist()
        ],
        "grid_coarse_cells": len(grid_coarse["features"]),
        "grid_fine_cells": len(grid_fine["features"]),
        "product_means": len(product_features),
        "point_samples": len(sample_features),
        "outputs": {
            "index": str(settings.embedding_index_path),
            "pca": str(settings.embedding_pca_path),
            "grid_1deg": str(settings.embedding_grid_coarse_path),
            "grid_0p25deg": str(settings.embedding_grid_fine_path),
            "product_pca": str(settings.embedding_product_pca_path),
            "samples": str(settings.embedding_samples_path),
        },
    }
    out_summary = settings.derived_dir / "embedding_viz_summary.json"
    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-per-product", type=int, default=48)
    ap.add_argument("--pca-target-samples", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(
        samples_per_product=args.samples_per_product,
        pca_target_samples=args.pca_target_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
