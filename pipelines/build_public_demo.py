#!/usr/bin/env python3
"""Build a static public-demo data pack (no NetCDF/HDF5, no private paths).

Writes under InFORM_Explorer/public_demo_site/ (Cloudflare Pages-ready after
frontend build). Does not publish or deploy.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import clear_settings_cache, get_settings  # noqa: E402
from app.services.catalog import clear_catalog_cache, load_catalog  # noqa: E402
from app.services.embedding_analysis import analysis_available, get_bundle, list_clusters  # noqa: E402
from app.services.netcdf_reader import read_point_series  # noqa: E402


REDACT_PATH = re.compile(
    r"(/media/|/scratch/|/home/|ashutoshtiwari|InSAR_foundation_model/Data|"
    r"InFORM_Global_Embeddings|127\.0\.0\.1|localhost)",
    re.I,
)


def _redact(text: str) -> str:
    return REDACT_PATH.sub("[local-path]", text)


def _sanitize_product(p: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "product_id": p["product_id"],
        "corpus_id": p["corpus_id"],
        "display_domain": p["display_domain"],
        "dataset": p["dataset"],
        "display_name": p.get("display_name") or p["dataset"],
        "group_id": p.get("group_id"),
        "group_label": p.get("group_label"),
        "place_name": p.get("place_name"),
        "shard_index": p.get("shard_index"),
        "shard_count": p.get("shard_count"),
        "source_id": p.get("source_id") or p["product_id"],
        "n_points": p["n_points"],
        "center_lon": p["center_lon"],
        "center_lat": p["center_lat"],
        "min_lon": p.get("min_lon"),
        "max_lon": p.get("max_lon"),
        "min_lat": p.get("min_lat"),
        "max_lat": p.get("max_lat"),
        "native_unit": p.get("native_unit"),
        "unit_evidence": p.get("unit_evidence"),
        "embedding_status": p.get("embedding_status"),
        "exported_rows": p.get("exported_rows"),
        "date_start": p.get("date_start"),
        "date_end": p.get("date_end"),
        "color": p.get("color"),
        # Explicitly omit absolute source_file / workstation paths.
        "source_file": None,
        "source_exists": False,
        "demo_note": "Source NetCDF paths are omitted in the public demo pack.",
    }
    return out


def _scrub(obj: Any) -> Any:
    """Recursively drop private path fields / redact path-like strings."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k in {"source_file", "data_root", "embeddings_root", "path", "abs_path"}:
                continue
            if isinstance(v, str) and REDACT_PATH.search(v):
                continue
            out[k] = _scrub(v)
        return out
    if isinstance(obj, list):
        return [_scrub(x) for x in obj]
    if isinstance(obj, str) and REDACT_PATH.search(obj):
        return _redact(obj)
    return obj


def _filter_geojson(path: Path, strip_keys: Optional[List[str]] = None) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        gj = json.load(f)
    _ = strip_keys  # reserved for callers; scrub handles keys recursively
    return _scrub(gj)



def _pick_demo_histories(settings) -> List[Dict[str, Any]]:
    """Curate a small set of real NetCDF histories for the static demo."""
    picks: List[Dict[str, Any]] = []
    catalog = load_catalog(settings)

    # Prefer analysis cluster representatives (already inspected) + Galapagos + Urban
    if analysis_available(settings):
        bundle = get_bundle(settings)
        for ckey, summary in bundle["summaries"].items():
            for rep in (summary.get("representatives") or [])[:1]:
                picks.append(
                    {
                        "product_id": rep["product_id"],
                        "point_id": int(rep["point_id"]),
                        "corpus_id": rep.get("corpus_id"),
                        "reason": f"cluster_{ckey}_representative",
                    }
                )

    # Ensure Galapagos + one Urban if missing
    want = [
        ("Galapagos::Galapagos_T128_shard_0001", 1765, "galapagos_demo"),
        ("Urban::Abuja", None, "urban_demo"),
    ]
    have = {(p["product_id"], p["point_id"]) for p in picks}
    # For Urban, take a point from sample_points geojson
    sample_pts = {}
    sp = settings.sample_points_path
    if sp.is_file():
        gj = json.loads(sp.read_text(encoding="utf-8"))
        for f in gj.get("features") or []:
            props = f.get("properties") or {}
            pid = props.get("product_id")
            if pid and pid not in sample_pts:
                sample_pts[pid] = int(props["point_id"])

    for product_id, point_id, reason in want:
        if point_id is None:
            point_id = sample_pts.get(product_id)
        if point_id is None:
            continue
        if (product_id, point_id) in have:
            continue
        picks.append({"product_id": product_id, "point_id": point_id, "reason": reason})

    # Deduplicate / cap
    seen = set()
    uniq = []
    for p in picks:
        key = (p["product_id"], p["point_id"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
        if len(uniq) >= 12:
            break

    histories = []
    by_id = {p.product_id: p for p in catalog.products}
    for pick in uniq:
        product = by_id.get(pick["product_id"])
        if not product or not product.source_file:
            continue
        src = Path(product.source_file)
        if not src.is_file():
            continue
        try:
            payload = read_point_series(
                src,
                int(pick["point_id"]),
                corpus_id=product.corpus_id,
                reference_mode="first_finite",
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {pick}: {exc}")
            continue
        histories.append(
            {
                "key": f"{pick['product_id']}::{pick['point_id']}",
                "product_id": pick["product_id"],
                "point_id": int(pick["point_id"]),
                "corpus_id": product.corpus_id,
                "display_domain": product.display_domain,
                "display_name": getattr(product, "display_name", None)
                or (product.model_dump().get("display_name") if hasattr(product, "model_dump") else None),
                "reason": pick["reason"],
                "longitude": payload.get("longitude"),
                "latitude": payload.get("latitude"),
                "native_unit": payload.get("native_unit"),
                "unit_evidence": payload.get("unit_evidence"),
                "orientation": payload.get("orientation"),
                "n_epochs": payload.get("n_epochs"),
                "n_finite": payload.get("n_finite"),
                "first_acquisition": payload.get("first_acquisition"),
                "last_acquisition": payload.get("last_acquisition"),
                "reference_mode": "first_finite",
                "series": payload.get("series"),
                "notes": [
                    "Precomputed from the original NetCDF for the public demo.",
                    "Arbitrary point inspection requires the local research deployment.",
                ],
                # No absolute path
                "source_file": None,
                "embedding_window": {
                    "date_start": product.date_start,
                    "date_end": product.date_end,
                }
                if product.date_start
                else None,
            }
        )
        print(f"  history {pick['product_id']} pt {pick['point_id']}")
    return histories


def build(out_dir: Path) -> Dict[str, Any]:
    clear_settings_cache()
    clear_catalog_cache()
    settings = get_settings()
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    with settings.catalog_path.open("r", encoding="utf-8") as f:
        cat = json.load(f)

    products = [_sanitize_product(p) for p in cat["products"]]
    summary = dict(cat["summary"])
    # Sanitize summary paths / notes
    summary["data_root"] = None
    summary["embeddings_root"] = None
    summary["footprints_source"] = "training footprints (derived)"
    summary["notes"] = [
        _redact(n)
        for n in (summary.get("notes") or [])
        if "EMBEDDINGS_ROOT" not in n and "/media/" not in n
    ]
    summary["notes"].insert(
        0,
        "Public demo pack: precomputed coverage and selected real histories only. "
        "Full NetCDF/HDF5 inspection is available in the local research build.",
    )
    summary["demo_mode"] = True
    summary["generated_at"] = datetime.now(timezone.utc).isoformat()

    # Drop private absolute paths from counts notes already handled
    catalog_out = {"summary": summary, "products": products}
    (data_dir / "catalog.json").write_text(json.dumps(catalog_out), encoding="utf-8")
    (data_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # Coverage layers
    copies = {
        "training_footprints.geojson": settings.footprints_derived_path,
        "product_centers.geojson": settings.centers_path,
        "domain_aggregates.geojson": settings.domain_aggregates_path,
        "embedding_grid_1deg.geojson": settings.embedding_grid_coarse_path,
        "embedding_product_pca.geojson": settings.embedding_product_pca_path,
        "sample_points.geojson": settings.sample_points_path,
    }
    for name, src in copies.items():
        if src.is_file():
            gj = _filter_geojson(src)
            # Attach display names onto footprints/centers when product_id present
            labels = {p["product_id"]: p for p in products}
            for feat in gj.get("features") or []:
                props = feat.get("properties") or {}
                pid = props.get("product_id")
                if pid in labels:
                    props["display_name"] = labels[pid]["display_name"]
                    props["group_label"] = labels[pid].get("group_label")
                    props.pop("source_file", None)
                feat["properties"] = props
            (data_dir / name).write_text(json.dumps(gj), encoding="utf-8")

    # Analysis layers
    if settings.cluster_map_path.is_file():
        (data_dir / "cluster_map.geojson").write_text(
            json.dumps(_filter_geojson(settings.cluster_map_path)), encoding="utf-8"
        )
    if settings.unusual_map_path.is_file():
        (data_dir / "unusual_map.geojson").write_text(
            json.dumps(_filter_geojson(settings.unusual_map_path)), encoding="utf-8"
        )
    if settings.cluster_summaries_path.is_file():
        summaries = json.loads(settings.cluster_summaries_path.read_text(encoding="utf-8"))
        # Strip any paths from representatives
        for s in summaries.values():
            for rep in s.get("representatives") or []:
                rep.pop("source_file", None)
                if isinstance(rep.get("descriptors"), dict):
                    rep["descriptors"].pop("error", None)
        (data_dir / "cluster_summaries.json").write_text(json.dumps(summaries), encoding="utf-8")

    if settings.analysis_meta_path.is_file():
        meta = json.loads(settings.analysis_meta_path.read_text(encoding="utf-8"))
        meta["embeddings_root"] = None
        meta["notes"] = [_redact(n) for n in (meta.get("notes") or [])]
        (data_dir / "analysis_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    explain = {
        "title": "What is an InFORM embedding?",
        "summary": (
            "An InFORM embedding is a 128-number representation learned from an InSAR "
            "displacement history. Points with nearby embeddings have similar learned "
            "temporal representations. The Explorer lets you compare those representations "
            "with actual observations."
        ),
        "bullets": [
            "This public demo serves precomputed coverage, clusters, and selected real histories.",
            "Arbitrary NetCDF point inspection and live nearest-neighbor search require the local research build.",
            "Cluster IDs are numeric pending scientific interpretation of representative histories.",
            "Unusualness is embedding-space distance to a cluster centroid — not hazard probability.",
        ],
        "demo_mode": True,
    }
    (data_dir / "explain.json").write_text(json.dumps(explain), encoding="utf-8")

    print("Extracting curated real displacement histories…")
    histories = _pick_demo_histories(settings)
    hist_index = {
        "n": len(histories),
        "keys": [h["key"] for h in histories],
        "limitation": (
            "Only selected product/point pairs ship precomputed histories with this hosted map. "
            "Other clicks report that clearly instead of inventing values. "
            "Use the local Explorer + NetCDF for arbitrary points."
        ),
    }
    (data_dir / "histories_index.json").write_text(json.dumps(hist_index), encoding="utf-8")
    hist_dir = data_dir / "histories"
    hist_dir.mkdir(exist_ok=True)
    for h in histories:
        safe = h["key"].replace("/", "_").replace(":", "_")
        (hist_dir / f"{safe}.json").write_text(json.dumps(h), encoding="utf-8")

    # Ensure curated histories are clickable on the coverage sample layer.
    sample_path = data_dir / "sample_points.geojson"
    if sample_path.is_file() and histories:
        sample_gj = json.loads(sample_path.read_text(encoding="utf-8"))
        existing_keys = {
            (
                (f.get("properties") or {}).get("product_id"),
                (f.get("properties") or {}).get("point_id"),
            )
            for f in sample_gj.get("features") or []
        }
        labels = {p["product_id"]: p for p in products}
        for h in histories:
            key = (h["product_id"], h["point_id"])
            if key in existing_keys:
                continue
            meta = labels.get(h["product_id"], {})
            sample_gj.setdefault("features", []).append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [h["longitude"], h["latitude"]],
                    },
                    "properties": {
                        "product_id": h["product_id"],
                        "point_id": h["point_id"],
                        "corpus_id": h["corpus_id"],
                        "display_domain": h["display_domain"],
                        "display_name": h.get("display_name") or meta.get("display_name"),
                        "native_unit": h.get("native_unit"),
                        "orientation": h.get("orientation"),
                        "demo_history": True,
                        "color": meta.get("color"),
                    },
                }
            )
        sample_path.write_text(json.dumps(_scrub(sample_gj)), encoding="utf-8")


    clusters_payload = None
    try:
        clusters_payload = list_clusters(settings)
        # Sanitize
        clusters_payload = {
            "selected_k": clusters_payload.get("selected_k"),
            "selection_rationale": clusters_payload.get("selection_rationale"),
            "clusters": [
                {
                    "cluster_id": c["cluster_id"],
                    "label": c["label"],
                    "color": c["color"],
                    "population_in_sample": c["population_in_sample"],
                    "domain_mix": c.get("domain_mix"),
                    "interpretation_note": c.get("interpretation_note"),
                }
                for c in clusters_payload.get("clusters") or []
            ],
        }
        (data_dir / "clusters.json").write_text(json.dumps(clusters_payload), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print("clusters skip", exc)

    manifest = {
        "schema": "inform-explorer-public-demo-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "public_demo",
        "capabilities": {
            "coverage_map": True,
            "domain_filters": True,
            "product_catalog": True,
            "cluster_map": settings.cluster_map_path.is_file(),
            "unusual_map": settings.unusual_map_path.is_file(),
            "pca_overlay": settings.embedding_grid_coarse_path.is_file(),
            "precomputed_histories": len(histories),
            "live_netcdf_inspector": False,
            "live_similar_points": False,
            "live_embedding_hdf5": False,
        },
        "attribution": [
            "Basemap: OpenFreeMap (OpenMapTiles / OpenStreetMap contributors)",
            "Map rendering: MapLibre GL",
            "Country labels for product naming: Natural Earth admin-0 (public domain)",
            "InFORM embeddings and displacement series: project scientific archive (curated excerpts only in this pack)",
        ],
        "limitations": [
            "Does not include the 99 GB Float16 embedding archive or original NetCDF products.",
            "Point inspector works only for precomputed demo histories; other points show an explicit limitation message.",
            "Similar-points and live HDF5 queries are disabled in public-demo mode.",
        ],
        "data_files": sorted(p.name for p in data_dir.iterdir() if p.is_file()),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_dir), "histories": len(histories), "products": len(products)}, indent=2))
    return manifest


def main():
    out = EXPLORER_ROOT / "public_demo_site"
    build(out)


if __name__ == "__main__":
    main()
