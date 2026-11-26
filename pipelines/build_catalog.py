#!/usr/bin/env python3
"""Build Explorer catalog + training footprint GeoJSON from local real data.

Read-only with respect to DATA_ROOT and EMBEDDINGS_ROOT.
Writes only into DERIVED_DIR.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow running without installing the package
EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

import yaml  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.services.corpora import (  # noqa: E402
    corpus_lookup,
    excluded_training_families,
    family_to_corpus,
    load_corpora_config,
)
from app.services.embeddings import (  # noqa: E402
    index_manifests_by_source,
    match_manifest_for_product,
    summarize_embeddings_root,
)


def _load_inventory_reference() -> Dict[str, Any]:
    path = EXPLORER_ROOT / "configs" / "inventory_reference.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _bbox_from_geometry(geom: Dict[str, Any]) -> Dict[str, float]:
    coords: List[List[float]] = []

    def walk(g):
        t = g.get("type")
        if t == "Polygon":
            for ring in g.get("coordinates") or []:
                coords.extend(ring)
        elif t == "MultiPolygon":
            for poly in g.get("coordinates") or []:
                for ring in poly:
                    coords.extend(ring)
        elif t == "Point":
            coords.append(g.get("coordinates") or [0, 0])

    walk(geom)
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return {
        "min_lon": min(lons),
        "max_lon": max(lons),
        "min_lat": min(lats),
        "max_lat": max(lats),
    }


def _product_id(corpus_id: str, dataset: str) -> str:
    safe = dataset.replace("/", "__")
    return f"{corpus_id}::{safe}"


def _rel_to_data_root(source_file: str, data_root: Path) -> Optional[str]:
    try:
        return str(Path(source_file).resolve().relative_to(data_root.resolve()))
    except Exception:
        return None


def build(settings=None, enrich_epochs: bool = False) -> Dict[str, Any]:
    settings = settings or get_settings()
    load_corpora_config.cache_clear()
    corpora = corpus_lookup()
    fam_map = family_to_corpus()
    excluded = excluded_training_families()

    footprints_src = Path(settings.footprints_geojson)
    if not footprints_src.is_file():
        raise FileNotFoundError(f"Footprints GeoJSON not found: {footprints_src}")

    with footprints_src.open("r", encoding="utf-8") as f:
        gj = json.load(f)

    emb_index = index_manifests_by_source(settings.embeddings_root)
    emb_summary = summarize_embeddings_root(settings.embeddings_root)

    products: List[Dict[str, Any]] = []
    out_features: List[Dict[str, Any]] = []
    notes: List[str] = [
        "Catalog built from local training footprint GeoJSON + on-disk source existence checks.",
        "Only the eight pretraining corpora are included; downstream/held-out families are excluded.",
        "Global embedding counts appear only when EMBEDDINGS_ROOT contains completed manifests.",
    ]

    skipped_excluded = 0
    skipped_unmapped = 0

    for feat in gj.get("features", []):
        props = feat.get("properties") or {}
        family = props.get("family")
        if family in excluded:
            skipped_excluded += 1
            continue
        corpus_id = fam_map.get(family) if family else None
        if not corpus_id:
            skipped_unmapped += 1
            continue

        meta = corpora[corpus_id]
        dataset = props.get("dataset") or Path(props.get("source_file", "unknown")).stem
        source_file = props.get("source_file") or ""
        source_exists = bool(source_file) and Path(source_file).is_file()
        n_points = int(props.get("n_longitude") or props.get("n_latitude") or props.get("n_points") or 0)
        bbox = _bbox_from_geometry(feat["geometry"])
        pid = _product_id(corpus_id, dataset)

        rel = _rel_to_data_root(source_file, Path(settings.data_root)) if source_file else None
        emb = None
        if emb_index:
            emb = match_manifest_for_product(
                emb_index,
                source_relpath=rel,
                dataset=dataset,
                source_file=source_file,
            )

        embedding_status = "absent"
        exported_rows = None
        date_start = date_end = checkpoint = None
        embedding_source_product = None
        if emb:
            embedding_status = "complete"
            exported_rows = emb.get("exported_rows")
            date_start = emb.get("date_start")
            date_end = emb.get("date_end")
            checkpoint = emb.get("checkpoint_sha256")
            embedding_source_product = emb.get("source_product")
        elif settings.embeddings_root:
            embedding_status = "absent"

        product = {
            "product_id": pid,
            "corpus_id": corpus_id,
            "display_domain": meta["display_domain"],
            "dataset": dataset,
            "source_file": source_file,
            "source_exists": source_exists,
            "n_points": n_points,
            "n_epochs": None,
            "center_lon": float(props.get("center_lon")),
            "center_lat": float(props.get("center_lat")),
            "min_lon": bbox["min_lon"],
            "max_lon": bbox["max_lon"],
            "min_lat": bbox["min_lat"],
            "max_lat": bbox["max_lat"],
            "width_deg": props.get("width_deg"),
            "height_deg": props.get("height_deg"),
            "first_acquisition": None,
            "last_acquisition": None,
            "displacement_orientation": None,
            "native_unit": meta.get("native_unit_default"),
            "unit_evidence": meta.get("unit_evidence"),
            "embedding_status": embedding_status if settings.embeddings_root else "unknown",
            "exported_rows": exported_rows,
            "embedding_source_product": embedding_source_product,
            "date_start": date_start,
            "date_end": date_end,
            "checkpoint_sha256": checkpoint,
            "color": meta.get("color"),
        }
        products.append(product)

        out_props = {
            **product,
            "family": family,
            "category": props.get("category", "Training"),
        }
        out_features.append({"type": "Feature", "geometry": feat["geometry"], "properties": out_props})

    # Optional light epoch enrichment for a few existing small files is left to sample_points.
    if enrich_epochs:
        notes.append("enrich_epochs requested but deferred to sample_points / on-demand API reads.")

    # Corpus aggregates
    corpus_stats: Dict[str, Dict[str, Any]] = {}
    for cid, meta in corpora.items():
        corpus_stats[cid] = {
            "corpus_id": cid,
            "display_domain": meta["display_domain"],
            "color": meta["color"],
            "native_unit_default": meta["native_unit_default"],
            "unit_evidence": meta["unit_evidence"],
            "product_count": 0,
            "source_points": 0,
            "exported_embedding_rows": 0,
            "embedding_products_complete": 0,
        }
    for p in products:
        st = corpus_stats[p["corpus_id"]]
        st["product_count"] += 1
        st["source_points"] += int(p["n_points"] or 0)
        if p.get("embedding_status") == "complete":
            st["embedding_products_complete"] += 1
            st["exported_embedding_rows"] += int(p.get("exported_rows") or 0)

    for st in corpus_stats.values():
        if not settings.embeddings_root:
            st["exported_embedding_rows"] = None
            st["embedding_products_complete"] = None

    total_emb_rows = None
    emb_complete = 0
    archive_emb_rows = None
    archive_emb_products = None
    if settings.embeddings_root:
        emb_complete = sum(1 for p in products if p.get("embedding_status") == "complete")
        total_emb_rows = sum(int(p.get("exported_rows") or 0) for p in products if p.get("exported_rows"))
        archive_emb_rows = emb_summary.get("exported_rows_sum")
        archive_emb_products = emb_summary.get("manifest_count")

    if not settings.embeddings_root:
        notes.append(
            "EMBEDDINGS_ROOT is unset. Embedding status is unknown; stage ARC "
            "InFORM_Global_Embeddings_F16_v0.4 samples to enable join."
        )
    else:
        notes.append(
            f"Embeddings archive (live): manifests={archive_emb_products}, "
            f"exported_rows_sum={archive_emb_rows:,}"
            if isinstance(archive_emb_rows, int)
            else f"Embeddings archive (live): {emb_summary}"
        )
        notes.append(
            f"Catalog-joined complete products: {emb_complete}; "
            f"joined exported rows: {total_emb_rows:,}"
            if isinstance(total_emb_rows, int)
            else f"Catalog-joined complete products: {emb_complete}"
        )

    notes.append(f"Skipped excluded non-training families: {skipped_excluded}")
    notes.append(f"Skipped unmapped families: {skipped_unmapped}")

    inv = _load_inventory_reference()
    arc_by_corpus = dict(inv.get("corpora") or {})
    local_total = len(products)
    arc_total = int(inv.get("total_products") or 0)
    corpus_deltas = []
    for cid, st in corpus_stats.items():
        arc_n = int(arc_by_corpus.get(cid, 0))
        local_n = int(st["product_count"])
        st["arc_inventory_products"] = arc_n
        if arc_n != local_n:
            corpus_deltas.append(f"{cid}: ARC inventory {arc_n} vs local catalog {local_n}")

    sample_count = 0
    sample_path = settings.sample_points_path
    if sample_path.is_file():
        try:
            sample_gj = json.loads(sample_path.read_text(encoding="utf-8"))
            sample_count = len(sample_gj.get("features") or [])
        except Exception:
            sample_count = 0

    emb_snapshot = inv.get("embedding_audit_snapshot") or {}
    counts = {
        "arc_inventory_products": arc_total,
        "arc_eligible_measurement_points": inv.get("eligible_measurement_point_records"),
        "local_catalog_products": local_total,
        "local_source_points": sum(int(p["n_points"] or 0) for p in products),
        "local_products_on_disk": sum(1 for p in products if p["source_exists"]),
        "map_sample_points": sample_count,
        "embedding_products_complete": emb_complete if settings.embeddings_root else None,
        "embedding_rows_total": total_emb_rows,
        "embedding_archive_products": archive_emb_products,
        "embedding_archive_rows": archive_emb_rows,
        "embedding_status": (
            "local_archive"
            if settings.embeddings_root and archive_emb_products
            else ("staged_manifests" if settings.embeddings_root else "not_staged_locally")
        ),
        "embedding_audit_snapshot": {
            "as_of": emb_snapshot.get("as_of"),
            "completed_products": emb_snapshot.get("completed_products"),
            "exported_rows": emb_snapshot.get("exported_rows"),
            "note": emb_snapshot.get("note"),
        }
        if not settings.embeddings_root
        else None,
        "product_count_delta_local_minus_arc": local_total - arc_total,
        "corpus_count_differences": corpus_deltas,
    }
    notes.append(
        f"ARC inventory reference ({inv.get('as_of')}): {arc_total} products; "
        f"local catalog: {local_total} (delta {local_total - arc_total})."
    )
    if corpus_deltas:
        notes.append("Per-corpus inventory differences: " + "; ".join(corpus_deltas))
    notes.append(
        f"Map inspector samples currently available: {sample_count} "
        "(deterministic subset, not the full archive)."
    )
    if not settings.embeddings_root:
        notes.append(
            "Embedding counts are not live. A labeled historical audit snapshot is attached "
            "for reference only until EMBEDDINGS_ROOT manifests are staged."
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(settings.data_root),
        "embeddings_root": str(settings.embeddings_root) if settings.embeddings_root else None,
        "footprints_source": str(footprints_src),
        "total_products": local_total,
        "total_source_points": counts["local_source_points"],
        "products_with_source_file": counts["local_products_on_disk"],
        "embedding_products_complete": emb_complete if settings.embeddings_root else 0,
        "embedding_rows_total": total_emb_rows,
        "counts": counts,
        "corpora": list(corpus_stats.values()),
        "notes": notes,
    }

    settings.derived_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = settings.catalog_path
    with catalog_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "products": products}, f, indent=2)

    footprints_out = {
        "type": "FeatureCollection",
        "features": out_features,
    }
    with settings.footprints_derived_path.open("w", encoding="utf-8") as f:
        json.dump(footprints_out, f)

    # Product centers for low-zoom density (avoid overlapping footprint rectangles).
    center_features = []
    for p in products:
        center_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(p["center_lon"]), float(p["center_lat"])],
                },
                "properties": {
                    "product_id": p["product_id"],
                    "corpus_id": p["corpus_id"],
                    "display_domain": p["display_domain"],
                    "dataset": p["dataset"],
                    "n_points": p["n_points"],
                    "color": p["color"],
                },
            }
        )
    centers_path = settings.derived_dir / "product_centers.geojson"
    with centers_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": center_features}, f)

    # Domain aggregate polygons for global overview.
    family_src = (
        Path(settings.data_root)
        / "Dataset_extent_geojson_v2"
        / "05_training_by_family.geojson"
    )
    domain_features: List[Dict[str, Any]] = []
    if family_src.is_file():
        with family_src.open("r", encoding="utf-8") as f:
            family_gj = json.load(f)
        for feat in family_gj.get("features", []):
            props = feat.get("properties") or {}
            family = props.get("family")
            cid = fam_map.get(family)
            if not cid or cid not in corpora:
                continue
            meta = corpora[cid]
            domain_features.append(
                {
                    "type": "Feature",
                    "geometry": feat["geometry"],
                    "properties": {
                        "corpus_id": cid,
                        "display_domain": meta["display_domain"],
                        "color": meta["color"],
                        "n_footprints": props.get("n_footprints"),
                        "product_count": corpus_stats[cid]["product_count"],
                        "source_points": corpus_stats[cid]["source_points"],
                    },
                }
            )
    domain_path = settings.derived_dir / "domain_aggregates.geojson"
    with domain_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": domain_features}, f)

    with settings.summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {catalog_path}")
    print(f"Wrote {settings.footprints_derived_path} ({len(out_features)} features)")
    print(f"Wrote {centers_path} ({len(center_features)} centers)")
    print(f"Wrote {domain_path} ({len(domain_features)} domain aggregates)")
    print(
        f"Products local {summary['total_products']} | ARC inventory {arc_total} | "
        f"on disk {summary['products_with_source_file']}"
    )
    print(f"Total source points (local catalog): {summary['total_source_points']:,}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--enrich-epochs", action="store_true", help="Reserved; currently unused")
    args = ap.parse_args()
    build(enrich_epochs=args.enrich_epochs)


if __name__ == "__main__":
    main()
