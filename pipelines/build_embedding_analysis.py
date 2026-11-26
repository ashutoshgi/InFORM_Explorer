#!/usr/bin/env python3
"""Offline embedding analysis: balanced sample, MiniBatchKMeans, NN index, unusualness.

Read-only on EMBEDDINGS_ROOT / Data. Writes only under DERIVED_DIR/analysis/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPLORER_ROOT / "backend"))

from app.config import clear_settings_cache, get_settings  # noqa: E402
from app.services.catalog import clear_catalog_cache, load_catalog  # noqa: E402
from app.services.embeddings import (  # noqa: E402
    clear_embedding_caches,
    load_embedding_index,
    stride_sample_part,
)
from app.services.netcdf_reader import read_point_series  # noqa: E402

# Cartographic categorical palette for clusters (distinct from domain colors).
CLUSTER_PALETTE = [
    "#4c78a8",
    "#f58518",
    "#e45756",
    "#72b7b2",
    "#54a24b",
    "#eeca3b",
    "#b279a2",
    "#ff9da6",
    "#9d755d",
    "#bab0ac",
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
]

CHECKPOINT_SHA = "d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(x, dtype=np.float32), norm="l2", axis=1)


def _balanced_allocation(
    products_by_corpus: Dict[str, List[str]],
    target_total: int,
    min_per_corpus: int,
) -> Dict[str, int]:
    """Allocate samples with a floor so minority domains (e.g. Volcano) remain visible."""
    corpora = list(products_by_corpus.keys())
    n_c = len(corpora)
    floor = min(min_per_corpus, target_total // max(n_c, 1))
    alloc = {c: floor for c in corpora}
    remaining = target_total - floor * n_c
    # Weight remaining by sqrt(n_products) to avoid EGMS/COMET swallowing the budget.
    weights = {c: np.sqrt(max(len(products_by_corpus[c]), 1)) for c in corpora}
    wsum = sum(weights.values()) or 1.0
    for c in corpora:
        alloc[c] += int(remaining * weights[c] / wsum)
    # Fix rounding drift
    drift = target_total - sum(alloc.values())
    for c in corpora:
        if drift == 0:
            break
        alloc[c] += 1 if drift > 0 else -1
        drift += -1 if drift > 0 else 1
    return alloc


def _series_descriptors(series_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Derived descriptors from a real NetCDF history (not embedding features)."""
    vals = []
    days = []
    for s in series_payload.get("series") or []:
        if s.get("displacement") is None:
            continue
        vals.append(float(s["displacement"]))
        days.append(float(s["days_since_epoch"]))
    if len(vals) < 3:
        return {
            "n_finite": len(vals),
            "net_displacement": None,
            "los_velocity_per_year": None,
            "variability": None,
            "seasonal_strength": None,
            "abrupt_change": None,
            "native_unit": series_payload.get("native_unit"),
        }
    y = np.asarray(vals, dtype=np.float64)
    t = np.asarray(days, dtype=np.float64)
    net = float(y[-1] - y[0])
    # Linear LOS velocity (units / year)
    coef = np.polyfit((t - t[0]) / 365.25, y, 1)
    vel = float(coef[0])
    variability = float(np.std(y))
    # Seasonal strength: amplitude of annual sinusoid after linear detrend
    t_yr = (t - t[0]) / 365.25
    y_det = y - (coef[0] * t_yr + coef[1])
    if len(y_det) >= 8:
        design = np.column_stack(
            [np.sin(2 * np.pi * t_yr), np.cos(2 * np.pi * t_yr), np.ones_like(t_yr)]
        )
        try:
            beta, *_ = np.linalg.lstsq(design, y_det, rcond=None)
            seasonal = float(np.hypot(beta[0], beta[1]))
        except Exception:
            seasonal = None
    else:
        seasonal = None
    abrupt = float(np.max(np.abs(np.diff(y)))) if y.size > 1 else None
    return {
        "n_finite": int(y.size),
        "net_displacement": net,
        "los_velocity_per_year": vel,
        "variability": variability,
        "seasonal_strength": seasonal,
        "abrupt_change": abrupt,
        "native_unit": series_payload.get("native_unit"),
        "first_acquisition": series_payload.get("first_acquisition"),
        "last_acquisition": series_payload.get("last_acquisition"),
    }


def _descriptor_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    """Simple comparable distance on standardized descriptors (unit-aware caveat)."""
    keys = ["net_displacement", "los_velocity_per_year", "variability", "seasonal_strength", "abrupt_change"]
    diffs = []
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            continue
        # Prefer relative scale when magnitudes differ a lot
        scale = max(abs(va), abs(vb), 1e-6)
        diffs.append(abs(va - vb) / scale)
    if not diffs:
        return None
    return float(np.mean(diffs))


def collect_balanced_sample(
    index: Dict[str, Any],
    *,
    target_total: int,
    seed: int,
    min_per_corpus: int = 2500,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    products: Dict[str, Any] = index["products"]
    by_corpus: Dict[str, List[str]] = defaultdict(list)
    for pid, entry in products.items():
        by_corpus[str(entry["corpus_id"])].append(pid)

    alloc = _balanced_allocation(by_corpus, target_total, min_per_corpus)
    rng = np.random.default_rng(seed)
    emb_chunks: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []

    for corpus_id, budget in alloc.items():
        pids = by_corpus.get(corpus_id) or []
        if not pids or budget <= 0:
            continue
        # Shuffle products; ensure all products get at least 1 when budget allows
        order = list(pids)
        rng.shuffle(order)
        per = max(1, budget // len(order))
        leftover = budget - per * len(order)
        for i, pid in enumerate(order):
            take = per + (1 if i < leftover else 0)
            if take <= 0:
                continue
            entry = products[pid]
            parts = entry.get("parts") or []
            if not parts:
                continue
            part = parts[int(rng.integers(0, len(parts)))]
            part_path = Path(entry["product_dir"]) / part["file"]
            if not part_path.is_file():
                continue
            emb, pids_arr, lons, lats, vfs = stride_sample_part(
                part_path, take, seed=seed + hash(pid) % 10_000
            )
            if emb.shape[0] == 0:
                continue
            emb_chunks.append(emb.astype(np.float32))
            for j in range(emb.shape[0]):
                meta.append(
                    {
                        "product_id": pid,
                        "corpus_id": corpus_id,
                        "display_domain": entry.get("display_domain"),
                        "point_id": int(pids_arr[j]),
                        "lon": float(lons[j]),
                        "lat": float(lats[j]),
                        "valid_fraction": float(vfs[j]),
                        "source_product": entry.get("source_product"),
                        "source_file": entry.get("source_file"),
                        "exported_rows": entry.get("exported_rows"),
                        "date_start": entry.get("date_start"),
                        "date_end": entry.get("date_end"),
                        "native_unit_default": None,
                        "checkpoint_sha256": entry.get("checkpoint_sha256") or CHECKPOINT_SHA,
                    }
                )
        print(f"  corpus {corpus_id}: requested≈{budget}, collected so far {len(meta)}")

    if not emb_chunks:
        raise RuntimeError("No embeddings collected for analysis sample")
    X = np.vstack(emb_chunks).astype(np.float32)
    # Trim if overshot
    if X.shape[0] > target_total:
        X = X[:target_total]
        meta = meta[:target_total]
    return X, meta


def evaluate_kmeans(
    X_norm: np.ndarray,
    *,
    ks: List[int],
    seed: int,
) -> Tuple[int, Dict[str, Any], MiniBatchKMeans]:
    """Select k using silhouette, domain-aware later; stability via ARI across seeds."""
    rng = np.random.default_rng(seed)
    n = X_norm.shape[0]
    sil_idx = rng.choice(n, size=min(8000, n), replace=False)
    results = []
    models: Dict[int, MiniBatchKMeans] = {}

    for k in ks:
        km = MiniBatchKMeans(
            n_clusters=k,
            random_state=seed,
            batch_size=2048,
            n_init=10,
            max_iter=200,
        )
        labels = km.fit_predict(X_norm)
        models[k] = km
        sil = float(silhouette_score(X_norm[sil_idx], labels[sil_idx], metric="euclidean"))
        # Stability: second fit with different seed
        km2 = MiniBatchKMeans(
            n_clusters=k,
            random_state=seed + 17,
            batch_size=2048,
            n_init=10,
            max_iter=200,
        )
        labels2 = km2.fit_predict(X_norm)
        stab_idx = rng.choice(n, size=min(20000, n), replace=False)
        ari = float(adjusted_rand_score(labels[stab_idx], labels2[stab_idx]))
        sizes = np.bincount(labels, minlength=k)
        balance = float(sizes.min() / max(sizes.max(), 1))
        score = 0.45 * sil + 0.40 * ari + 0.15 * balance
        results.append(
            {
                "k": k,
                "silhouette": sil,
                "stability_ari": ari,
                "size_balance_min_over_max": balance,
                "inertia": float(km.inertia_),
                "cluster_sizes": sizes.tolist(),
                "score": score,
            }
        )
        print(
            f"  k={k}: silhouette={sil:.3f} ARI={ari:.3f} balance={balance:.3f} score={score:.3f}"
        )

    best = max(results, key=lambda r: r["score"])
    return int(best["k"]), {"candidates": results, "selected": best}, models[int(best["k"])]


def build(
    *,
    target_samples: int = 72000,
    seed: int = 42,
    ks: Optional[List[int]] = None,
    map_points: int = 24000,
    unusual_top: int = 2500,
    reps_per_cluster: int = 5,
) -> Dict[str, Any]:
    ks = ks or [8, 12, 16]
    clear_settings_cache()
    clear_catalog_cache()
    clear_embedding_caches()
    settings = get_settings()
    if not settings.embeddings_root:
        raise FileNotFoundError("EMBEDDINGS_ROOT required")

    t0 = time.time()
    index = load_embedding_index(settings)
    if not index:
        raise FileNotFoundError("Run pipelines/build_embedding_viz.py first (embedding_index.json)")

    catalog = load_catalog(settings)
    unit_by_corpus = {c.corpus_id: c.native_unit_default for c in catalog.summary.corpora}

    print("Collecting geographically/scientifically balanced embedding sample…")
    X, meta = collect_balanced_sample(index, target_total=target_samples, seed=seed)
    for m in meta:
        m["native_unit_default"] = unit_by_corpus.get(m["corpus_id"])

    print(f"Sample shape: {X.shape}; domains: {Counter(m['corpus_id'] for m in meta)}")
    X_norm = _l2_normalize(X)

    print("Evaluating MiniBatchKMeans k ∈", ks)
    best_k, k_report, km = evaluate_kmeans(X_norm, ks=ks, seed=seed)
    labels = km.predict(X_norm)
    centers = np.asarray(km.cluster_centers_, dtype=np.float64)

    # Domain mix / diversity per cluster (for selection rationale + UI)
    domain_mix: Dict[str, Dict[str, int]] = {}
    for lab, m in zip(labels, meta):
        key = str(int(lab))
        domain_mix.setdefault(key, {})
        d = m["display_domain"] or m["corpus_id"]
        domain_mix[key][d] = domain_mix[key].get(d, 0) + 1

    # Unusualness: cosine distance to assigned centroid (1 - dot for unit vectors)
    # Centers from MiniBatchKMeans on L2-normalized data are not guaranteed unit-norm.
    centers_n = _l2_normalize(centers.astype(np.float32))
    dots = np.sum(X_norm * centers_n[labels], axis=1)
    dist = 1.0 - np.clip(dots, -1.0, 1.0)
    # Percentile within same cluster
    pct = np.zeros(len(meta), dtype=np.float64)
    for c in range(best_k):
        mask = labels == c
        if not np.any(mask):
            continue
        dsub = dist[mask]
        order = dsub.argsort()
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(0, 100, num=order.size, endpoint=True)
        pct[mask] = ranks

    # NN index (cosine via L2-normalized Euclidean)
    print("Fitting NearestNeighbors index…")
    nn = NearestNeighbors(metric="euclidean", algorithm="auto", n_neighbors=min(50, len(meta)))
    nn.fit(X_norm)

    settings.analysis_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(nn, settings.nn_index_path)

    product_ids = sorted({m["product_id"] for m in meta})
    product_to_idx = {p: i for i, p in enumerate(product_ids)}
    corpus_ids = sorted({m["corpus_id"] for m in meta})
    corpus_to_idx = {c: i for i, c in enumerate(corpus_ids)}

    np.savez_compressed(
        settings.analysis_sample_path,
        embeddings=X.astype(np.float16),
        embeddings_norm=X_norm.astype(np.float16),
        lon=np.asarray([m["lon"] for m in meta], dtype=np.float64),
        lat=np.asarray([m["lat"] for m in meta], dtype=np.float64),
        point_id=np.asarray([m["point_id"] for m in meta], dtype=np.int64),
        product_idx=np.asarray([product_to_idx[m["product_id"]] for m in meta], dtype=np.int32),
        corpus_idx=np.asarray([corpus_to_idx[m["corpus_id"]] for m in meta], dtype=np.int32),
        cluster_id=labels.astype(np.int32),
        unusual_distance=dist.astype(np.float32),
        unusual_percentile=pct.astype(np.float32),
    )

    np.savez_compressed(
        settings.cluster_model_path,
        centers=centers,
        centers_norm=centers_n,
        k=np.int64(best_k),
        seed=np.int64(seed),
        inertia=np.float64(km.inertia_),
    )

    # Representative members per cluster (closest to centroid) + descriptors from NetCDF
    print("Computing cluster representatives and NetCDF descriptors…")
    summaries: Dict[str, Any] = {}
    for c in range(best_k):
        idxs = np.flatnonzero(labels == c)
        if idxs.size == 0:
            continue
        dsub = dist[idxs]
        order = idxs[np.argsort(dsub)]
        rep_idxs = order[:reps_per_cluster].tolist()
        # also a mid and far example for diversity
        if idxs.size > reps_per_cluster + 2:
            rep_idxs.append(int(order[len(order) // 2]))
            rep_idxs.append(int(order[-1]))
        reps = []
        for ri in rep_idxs:
            m = meta[ri]
            desc = None
            try:
                src = Path(m["source_file"]) if m.get("source_file") else None
                if src and src.is_file():
                    payload = read_point_series(
                        src,
                        int(m["point_id"]),
                        corpus_id=m["corpus_id"],
                        reference_mode="first_finite",
                    )
                    desc = _series_descriptors(payload)
            except Exception as exc:  # noqa: BLE001
                desc = {"error": str(exc)}
            reps.append(
                {
                    "sample_index": int(ri),
                    "product_id": m["product_id"],
                    "corpus_id": m["corpus_id"],
                    "display_domain": m["display_domain"],
                    "point_id": m["point_id"],
                    "lon": m["lon"],
                    "lat": m["lat"],
                    "unusual_distance": float(dist[ri]),
                    "unusual_percentile": float(pct[ri]),
                    "descriptors": desc,
                    "date_start": m.get("date_start"),
                    "date_end": m.get("date_end"),
                    "native_unit_default": m.get("native_unit_default"),
                }
            )
        mix = domain_mix.get(str(c), {})
        summaries[str(c)] = {
            "cluster_id": c,
            "label": f"Cluster {c}",
            "color": CLUSTER_PALETTE[c % len(CLUSTER_PALETTE)],
            "population_in_sample": int(idxs.size),
            "domain_mix": mix,
            "domain_entropy": float(
                -sum(
                    (n / idxs.size) * np.log(n / idxs.size + 1e-12)
                    for n in mix.values()
                )
            )
            if idxs.size
            else 0.0,
            "mean_unusual_distance": float(dist[idxs].mean()),
            "representatives": reps,
            "interpretation_note": (
                "Numeric ID only. Descriptive hazard labels are withheld until "
                "representative displacement histories are inspected."
            ),
        }

    with settings.cluster_summaries_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    # Cluster map GeoJSON (subsample for browser)
    rng = np.random.default_rng(seed)
    map_idx = np.arange(len(meta))
    if len(meta) > map_points:
        # Stratify by cluster
        keep = []
        per = max(50, map_points // best_k)
        for c in range(best_k):
            idxs = np.flatnonzero(labels == c)
            if idxs.size == 0:
                continue
            take = min(per, idxs.size)
            keep.extend(rng.choice(idxs, size=take, replace=False).tolist())
        map_idx = np.asarray(keep, dtype=np.int64)

    cluster_features = []
    for i in map_idx:
        m = meta[int(i)]
        cid = int(labels[i])
        cluster_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [m["lon"], m["lat"]]},
                "properties": {
                    "sample_index": int(i),
                    "product_id": m["product_id"],
                    "corpus_id": m["corpus_id"],
                    "display_domain": m["display_domain"],
                    "point_id": m["point_id"],
                    "cluster_id": cid,
                    "cluster_color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                    "unusual_percentile": float(pct[i]),
                },
            }
        )
    with settings.cluster_map_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": cluster_features}, f)

    # Unusual map: highest percentiles
    unusual_order = np.argsort(-pct)[:unusual_top]
    unusual_features = []
    for i in unusual_order:
        m = meta[int(i)]
        cid = int(labels[i])
        unusual_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [m["lon"], m["lat"]]},
                "properties": {
                    "sample_index": int(i),
                    "product_id": m["product_id"],
                    "corpus_id": m["corpus_id"],
                    "display_domain": m["display_domain"],
                    "point_id": m["point_id"],
                    "cluster_id": cid,
                    "unusual_distance": float(dist[i]),
                    "unusual_percentile": float(pct[i]),
                    "cluster_color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                },
            }
        )
    with settings.unusual_map_path.open("w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": unusual_features}, f)

    meta_doc = {
        "schema": "inform-explorer-embedding-analysis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "embeddings_root": str(settings.embeddings_root),
        "checkpoint_sha256": CHECKPOINT_SHA,
        "seed": seed,
        "sample_count": len(meta),
        "embedding_dim": 128,
        "target_samples": target_samples,
        "domain_counts": dict(Counter(m["corpus_id"] for m in meta)),
        "display_domain_counts": dict(Counter(m["display_domain"] for m in meta)),
        "product_ids": product_ids,
        "corpus_ids": corpus_ids,
        "kmeans": k_report,
        "selected_k": best_k,
        "selection_rationale": (
            f"Selected k={best_k} by composite of silhouette, cross-seed ARI stability, "
            f"and cluster size balance on a balanced {len(meta)}-point sample. "
            "Cluster IDs are numeric pending time-series interpretation."
        ),
        "similarity_metric": "cosine (via L2-normalized Euclidean NearestNeighbors)",
        "unusualness_definition": (
            "1 - cosine_similarity(embedding, assigned_cluster_centroid); "
            "percentile ranked within the same cluster of the analysis sample. "
            "Labeled as embedding unusualness, not hazard probability."
        ),
        "cluster_palette": CLUSTER_PALETTE[:best_k],
        "map_points": len(cluster_features),
        "unusual_top": len(unusual_features),
        "notes": [
            "Analysis sample is stratified across eight domains; not a uniform draw from 574M rows.",
            "Nearest-neighbor queries use this reusable index; same-product scope may augment from HDF5.",
            "Do not interpret embedding proximity as identical physical causation.",
        ],
    }
    with settings.analysis_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_doc, f, indent=2)

    # Lightweight row meta sidecar (JSON lines would be huge; store compact arrays already in npz)
    # Store parallel string tables for API joins
    with (settings.analysis_dir / "sample_rows.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f)

    print(json.dumps({
        "selected_k": best_k,
        "sample_count": len(meta),
        "elapsed_sec": meta_doc["elapsed_sec"],
        "outputs": str(settings.analysis_dir),
    }, indent=2))
    return meta_doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-samples", type=int, default=72000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ks", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--map-points", type=int, default=24000)
    ap.add_argument("--unusual-top", type=int, default=2500)
    args = ap.parse_args()
    build(
        target_samples=args.target_samples,
        seed=args.seed,
        ks=list(args.ks),
        map_points=args.map_points,
        unusual_top=args.unusual_top,
    )


if __name__ == "__main__":
    main()
