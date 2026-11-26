#!/usr/bin/env python3
"""Enrich catalog products with human-readable labels and logical shard groups.

Place names come from verified coordinates against Natural Earth admin-0
boundaries (bundled under data/reference/). Hashed EGMS filenames are never
treated as geographic names.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import Point, shape
from shapely.prepared import prep

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import get_settings  # noqa: E402


def _load_countries(path: Path):
    with path.open("r", encoding="utf-8") as f:
        gj = json.load(f)
    countries = []
    for feat in gj.get("features") or []:
        props = feat.get("properties") or {}
        name = props.get("NAME") or props.get("ADMIN") or props.get("name")
        if not name:
            continue
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        countries.append((geom, prep(geom), str(name)))
    return countries


def country_at(lon: float, lat: float, countries) -> Optional[str]:
    pt = Point(float(lon), float(lat))
    for geom, prepared, name in countries:
        if prepared.contains(pt):
            return name
    # Near-coast fallback: nearest within ~2°
    best = None
    best_d = 1e9
    for geom, _prepared, name in countries:
        d = geom.distance(pt)
        if d < best_d:
            best_d = d
            best = name
    if best is not None and best_d < 2.0:
        return best
    return None


def logical_group_key(corpus_id: str, dataset: str) -> str:
    ds = dataset
    m = re.match(r"(signature_[0-9a-f]+)", ds, re.I)
    if corpus_id == "EGMS" and m:
        return f"EGMS::{m.group(1)}"
    base = re.sub(r"_shard_\d+$", "", ds, flags=re.I)
    base = re.sub(r"__egms_[0-9a-f]+$", "", base, flags=re.I)
    return f"{corpus_id}::{base}"


def shard_index(dataset: str) -> Optional[int]:
    m = re.search(r"_shard_(\d+)$", dataset, re.I)
    return int(m.group(1)) if m else None


def _pretty_token(tok: str) -> str:
    tok = tok.replace("_", " ")
    # Preserve track-like tokens
    if re.match(r"^[0-9]{3}[AD]$", tok, re.I):
        return tok.upper()
    if re.match(r"^T\d+[AD]?$", tok, re.I):
        return tok.upper()
    if re.match(r"^(ASC|DES)_P\d+_F\d+$", tok, re.I):
        return tok.upper().replace(" ", "")
    return tok


def human_label(
    *,
    corpus_id: str,
    display_domain: str,
    dataset: str,
    country: Optional[str],
    group_base: str,
    shard: Optional[int],
    n_shards: int,
) -> str:
    """Build a sidebar label; never invent places from hashes."""
    place = country
    base = re.sub(r"_shard_\d+$", "", dataset, flags=re.I)

    if corpus_id == "Urban":
        city = _pretty_token(base)
        return f"{city}" + (f", {place}" if place else "")

    if corpus_id == "Delta":
        # e.g. Amazon_DES_170 → Amazon · DES 170
        parts = base.split("_")
        name = parts[0]
        rest = " ".join(parts[1:]) if len(parts) > 1 else ""
        label = name if not rest else f"{name} · {rest}"
        return f"{label}" + (f" ({place})" if place else "")

    if corpus_id == "Snow":
        region = place or "High-latitude snow region"
        return f"{region} · {base}"

    if corpus_id == "Galapagos":
        return "Galápagos · T128" + (f" · shard {shard}" if shard and n_shards > 1 else "")

    if corpus_id == "Ganzi_Yushu":
        track = re.sub(r"_shard_\d+$", "", dataset, flags=re.I)
        label = f"Ganzi–Yushu · {track}"
        if place:
            label = f"{place} · {label}"
        if shard is not None and n_shards > 1:
            label += f" · shard {shard}/{n_shards:02d}" if False else f" · shard {shard} of {n_shards}"
        return label

    if corpus_id == "Arabia_Yemen_Oman":
        track = re.sub(r"_shard_\d+$", "", dataset, flags=re.I)
        label = f"{track}"
        if place:
            label = f"{place} · {label}"
        else:
            label = f"Arid / Red Sea · {label}"
        if shard is not None and n_shards > 1:
            label += f" · shard {shard} of {n_shards}"
        return label

    if corpus_id == "COMET_AHB":
        track = re.sub(r"_shard_\d+$", "", dataset, flags=re.I)
        # 001A_04784_201818 → track 001A
        m = re.match(r"^([0-9]{3}[AD])_(.+)$", track, re.I)
        track_id = m.group(1).upper() if m else track
        label = f"LiCSAR {track_id}"
        if place:
            label = f"{place} · {label}"
        if shard is not None and n_shards > 1:
            label += f" · shard {shard} of {n_shards}"
        return label

    if corpus_id == "EGMS":
        # Hash is an opaque site id — show short suffix + country only.
        m = re.match(r"signature_([0-9a-f]+)", dataset, re.I)
        short = (m.group(1)[:8] if m else "site")
        label = f"EGMS site {short}"
        if place:
            label = f"{place} · {label}"
        if shard is not None and n_shards > 1:
            label += f" · shard {shard} of {n_shards}"
        return label

    # Fallback: domain + cleaned dataset
    label = f"{display_domain} · {_pretty_token(base)}"
    if place:
        label = f"{place} · {label}"
    return label


def enrich(catalog_path: Path, countries_path: Path) -> Dict[str, Any]:
    with catalog_path.open("r", encoding="utf-8") as f:
        cat = json.load(f)
    countries = _load_countries(countries_path)

    products: List[Dict[str, Any]] = cat["products"]
    # First pass: group membership
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in products:
        key = logical_group_key(p["corpus_id"], p["dataset"])
        groups[key].append(p)

    group_sizes = {k: len(v) for k, v in groups.items()}

    for p in products:
        key = logical_group_key(p["corpus_id"], p["dataset"])
        shard = shard_index(p["dataset"])
        n_shards = group_sizes[key]
        country = country_at(p["center_lon"], p["center_lat"], countries)
        base = re.sub(r"_shard_\d+$", "", p["dataset"], flags=re.I)
        m = re.match(r"(signature_[0-9a-f]+)", p["dataset"], re.I)
        group_base = m.group(1) if m else base
        display_name = human_label(
            corpus_id=p["corpus_id"],
            display_domain=p["display_domain"],
            dataset=p["dataset"],
            country=country,
            group_base=group_base,
            shard=shard,
            n_shards=n_shards,
        )
        p["display_name"] = display_name
        p["place_name"] = country
        p["group_id"] = key
        p["group_label"] = human_label(
            corpus_id=p["corpus_id"],
            display_domain=p["display_domain"],
            dataset=group_base if p["corpus_id"] != "EGMS" else f"{group_base}_shard_0001",
            country=country,
            group_base=group_base,
            shard=None,
            n_shards=1,
        )
        # Cleaner group label for EGMS
        if p["corpus_id"] == "EGMS":
            short = group_base.replace("signature_", "")[:8]
            p["group_label"] = (f"{country} · " if country else "") + f"EGMS site {short}"
        p["shard_index"] = shard
        p["shard_count"] = n_shards
        p["source_id"] = p["product_id"]  # exact id retained for inspector

    # Sort products: group then shard
    products.sort(
        key=lambda p: (
            p["display_domain"],
            p.get("group_label") or "",
            p.get("shard_index") or 0,
            p["dataset"],
        )
    )
    cat["products"] = products

    with catalog_path.open("w", encoding="utf-8") as f:
        json.dump(cat, f, indent=2)

    # Also write a compact label map for demos
    labels = {
        p["product_id"]: {
            "display_name": p["display_name"],
            "group_id": p["group_id"],
            "group_label": p["group_label"],
            "place_name": p.get("place_name"),
            "shard_index": p.get("shard_index"),
            "shard_count": p.get("shard_count"),
        }
        for p in products
    }
    out = EXPLORER_ROOT / "data" / "derived" / "product_labels.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump({"n": len(labels), "labels": labels}, f)

    print(f"Enriched {len(products)} products → {catalog_path}")
    print(f"Logical groups: {len(groups)} (multi-shard: {sum(1 for n in group_sizes.values() if n > 1)})")
    # Sample
    for cid in ("Urban", "EGMS", "COMET_AHB", "Snow", "Ganzi_Yushu"):
        sample = next((p for p in products if p["corpus_id"] == cid), None)
        if sample:
            print(f"  {cid}: {sample['display_name']}")
    return {"n": len(products), "groups": len(groups)}


def main():
    settings = get_settings()
    countries = EXPLORER_ROOT / "data" / "reference" / "ne_110m_admin_0_countries.geojson"
    if not countries.is_file():
        raise FileNotFoundError(countries)
    enrich(settings.catalog_path, countries)


if __name__ == "__main__":
    main()
