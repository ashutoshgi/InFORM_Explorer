"""Load offline embedding analysis indexes: NN, clusters, unusualness."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple  # Path used for NetCDF joins

import joblib
import numpy as np
from sklearn.preprocessing import normalize

from ..config import Settings, get_settings
from .embeddings import lookup_point_embedding, stride_sample_part, load_embedding_index, product_entry
from .netcdf_reader import read_point_series

SimilarityScope = Literal["same_product", "same_domain", "other_domains", "all"]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(x, dtype=np.float32), norm="l2", axis=1)


def _series_descriptors(series_payload: Dict[str, Any]) -> Dict[str, Any]:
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
    coef = np.polyfit((t - t[0]) / 365.25, y, 1)
    vel = float(coef[0])
    variability = float(np.std(y))
    t_yr = (t - t[0]) / 365.25
    y_det = y - (coef[0] * t_yr + coef[1])
    seasonal = None
    if len(y_det) >= 8:
        design = np.column_stack(
            [np.sin(2 * np.pi * t_yr), np.cos(2 * np.pi * t_yr), np.ones_like(t_yr)]
        )
        try:
            beta, *_ = np.linalg.lstsq(design, y_det, rcond=None)
            seasonal = float(np.hypot(beta[0], beta[1]))
        except Exception:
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
    keys = [
        "net_displacement",
        "los_velocity_per_year",
        "variability",
        "seasonal_strength",
        "abrupt_change",
    ]
    diffs = []
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            continue
        scale = max(abs(float(va)), abs(float(vb)), 1e-6)
        diffs.append(abs(float(va) - float(vb)) / scale)
    if not diffs:
        return None
    return float(np.mean(diffs))


@lru_cache
def _load_bundle(analysis_dir: str) -> Dict[str, Any]:
    root = Path(analysis_dir)
    meta = json.loads((root / "analysis_meta.json").read_text(encoding="utf-8"))
    sample = np.load(root / "analysis_sample.npz")
    rows = json.loads((root / "sample_rows.json").read_text(encoding="utf-8"))
    summaries = json.loads((root / "cluster_summaries.json").read_text(encoding="utf-8"))
    cluster_model = np.load(root / "cluster_model.npz")
    nn = joblib.load(root / "nn_index.joblib")
    return {
        "meta": meta,
        "sample": sample,
        "rows": rows,
        "summaries": summaries,
        "cluster_model": cluster_model,
        "nn": nn,
    }


def clear_analysis_cache() -> None:
    _load_bundle.cache_clear()


def analysis_available(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return settings.analysis_meta_path.is_file() and settings.analysis_sample_path.is_file()


def get_bundle(settings: Settings | None = None) -> Dict[str, Any]:
    settings = settings or get_settings()
    if not analysis_available(settings):
        raise FileNotFoundError(
            f"Analysis artifacts missing under {settings.analysis_dir}. "
            "Run pipelines/build_embedding_analysis.py"
        )
    return _load_bundle(str(settings.analysis_dir.resolve()))


def analysis_status(settings: Settings | None = None) -> Dict[str, Any]:
    settings = settings or get_settings()
    if not analysis_available(settings):
        return {"available": False, "path": str(settings.analysis_dir)}
    bundle = get_bundle(settings)
    meta = bundle["meta"]
    return {
        "available": True,
        "path": str(settings.analysis_dir),
        "sample_count": meta.get("sample_count"),
        "selected_k": meta.get("selected_k"),
        "selection_rationale": meta.get("selection_rationale"),
        "checkpoint_sha256": meta.get("checkpoint_sha256"),
        "seed": meta.get("seed"),
        "domain_counts": meta.get("domain_counts"),
        "similarity_metric": meta.get("similarity_metric"),
        "unusualness_definition": meta.get("unusualness_definition"),
        "kmeans": meta.get("kmeans"),
    }


def _query_embedding(
    product_id: str,
    point_id: int,
    settings: Settings,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    row = lookup_point_embedding(product_id, point_id, include_vector=True, settings=settings)
    if row and row.get("embedding"):
        vec = np.asarray(row["embedding"], dtype=np.float32).reshape(1, -1)
        return _l2_normalize(vec), row
    raise KeyError(f"Embedding not found for {product_id} point {point_id}")


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (1,d) unit, b (n,d) unit → cosine similarities."""
    return (b @ a.reshape(-1)).astype(np.float64)


def find_similar_points(
    *,
    product_id: str,
    point_id: int,
    scope: SimilarityScope = "all",
    k: int = 8,
    settings: Settings | None = None,
    include_series: bool = True,
) -> Dict[str, Any]:
    settings = settings or get_settings()
    bundle = get_bundle(settings)
    meta = bundle["meta"]
    rows: List[Dict[str, Any]] = bundle["rows"]
    sample = bundle["sample"]
    nn = bundle["nn"]
    Xn = np.asarray(sample["embeddings_norm"], dtype=np.float32)
    labels = np.asarray(sample["cluster_id"], dtype=np.int32)

    q_norm, q_row = _query_embedding(product_id, point_id, settings)
    q_corpus = None
    # Prefer catalog/index corpus
    idx = load_embedding_index(settings) or {}
    entry = product_entry(idx, product_id) if idx else None
    if entry:
        q_corpus = entry.get("corpus_id")
    else:
        # fallback from sample rows of same product
        for r in rows:
            if r["product_id"] == product_id:
                q_corpus = r["corpus_id"]
                break

    # Query descriptors
    q_desc = None
    q_series = None
    src = Path(entry["source_file"]) if entry and entry.get("source_file") else None
    if src and src.is_file() and include_series:
        try:
            q_series = read_point_series(
                src, point_id, corpus_id=q_corpus or "", reference_mode="first_finite"
            )
            q_desc = _series_descriptors(q_series)
        except Exception as exc:  # noqa: BLE001
            q_desc = {"error": str(exc)}

    # Candidate mask by scope
    product_ids: List[str] = meta["product_ids"]
    corpus_ids: List[str] = meta["corpus_ids"]
    product_idx = np.asarray(sample["product_idx"], dtype=np.int32)
    corpus_idx = np.asarray(sample["corpus_idx"], dtype=np.int32)

    mask = np.ones(len(rows), dtype=bool)
    # Exclude exact query if present in sample
    for i, r in enumerate(rows):
        if r["product_id"] == product_id and int(r["point_id"]) == int(point_id):
            mask[i] = False

    if scope == "same_product":
        if product_id in product_ids:
            pi = product_ids.index(product_id)
            mask &= product_idx == pi
        else:
            mask[:] = False
    elif scope == "same_domain":
        if q_corpus and q_corpus in corpus_ids:
            ci = corpus_ids.index(q_corpus)
            mask &= corpus_idx == ci
        else:
            mask[:] = False
    elif scope == "other_domains":
        if q_corpus and q_corpus in corpus_ids:
            ci = corpus_ids.index(q_corpus)
            mask &= corpus_idx != ci
        # else keep all

    neighbors: List[Dict[str, Any]] = []

    # Primary: reusable NN index with post-filtering
    n_fetch = min(len(rows), max(k * 40, 200))
    dists, inds = nn.kneighbors(q_norm, n_neighbors=n_fetch)
    # dists are Euclidean on unit vectors; cosine_sim = 1 - d^2/2
    for dist_e, j in zip(dists[0], inds[0]):
        j = int(j)
        if not mask[j]:
            continue
        cos = float(1.0 - 0.5 * float(dist_e) ** 2)
        r = rows[j]
        neighbors.append(
            {
                "rank": len(neighbors) + 1,
                "sample_index": j,
                "product_id": r["product_id"],
                "corpus_id": r["corpus_id"],
                "display_domain": r.get("display_domain"),
                "point_id": r["point_id"],
                "lon": r["lon"],
                "lat": r["lat"],
                "cosine_similarity": cos,
                "cluster_id": int(labels[j]),
                "date_start": r.get("date_start"),
                "date_end": r.get("date_end"),
                "native_unit_default": r.get("native_unit_default"),
                "source_product": r.get("source_product"),
            }
        )
        if len(neighbors) >= k:
            break

    # Same-product augmentation from HDF5 if index under-populated
    if scope == "same_product" and len(neighbors) < k and entry:
        product_dir = Path(entry["product_dir"])
        need = k - len(neighbors)
        extra: List[Dict[str, Any]] = []
        for part in entry.get("parts") or []:
            part_path = product_dir / part["file"]
            if not part_path.is_file():
                continue
            emb, pids, lons, lats, vfs = stride_sample_part(
                part_path, max(400, need * 80), seed=hash(product_id) % (2**31 - 1)
            )
            if emb.size == 0:
                continue
            # drop query point
            keep = pids != int(point_id)
            emb, pids, lons, lats = emb[keep], pids[keep], lons[keep], lats[keep]
            if emb.size == 0:
                continue
            bn = _l2_normalize(emb)
            sims = _cosine_sim(q_norm, bn)
            order = np.argsort(-sims)
            for oi in order[: need * 3]:
                extra.append(
                    {
                        "rank": 0,
                        "sample_index": None,
                        "product_id": product_id,
                        "corpus_id": entry.get("corpus_id"),
                        "display_domain": entry.get("display_domain"),
                        "point_id": int(pids[oi]),
                        "lon": float(lons[oi]),
                        "lat": float(lats[oi]),
                        "cosine_similarity": float(sims[oi]),
                        "cluster_id": None,
                        "date_start": entry.get("date_start"),
                        "date_end": entry.get("date_end"),
                        "native_unit_default": None,
                        "source_product": entry.get("source_product"),
                        "source": "hdf5_product_augment",
                    }
                )
            if len(extra) >= need * 3:
                break
        # merge unique by point_id
        seen = {n["point_id"] for n in neighbors}
        for e in sorted(extra, key=lambda x: -x["cosine_similarity"]):
            if e["point_id"] in seen:
                continue
            neighbors.append(e)
            seen.add(e["point_id"])
            if len(neighbors) >= k:
                break

    # Attach series + descriptor comparison
    for i, n in enumerate(neighbors):
        n["rank"] = i + 1
        n_src = None
        n_entry = product_entry(idx, n["product_id"]) if idx else None
        if n_entry and n_entry.get("source_file"):
            n_src = Path(n_entry["source_file"])
        if include_series and n_src and n_src.is_file():
            try:
                payload = read_point_series(
                    n_src,
                    int(n["point_id"]),
                    corpus_id=n.get("corpus_id") or "",
                    reference_mode="first_finite",
                )
                n_desc = _series_descriptors(payload)
                n["descriptors"] = n_desc
                n["series_preview"] = {
                    "native_unit": payload.get("native_unit"),
                    "n_epochs": payload.get("n_epochs"),
                    "n_finite": payload.get("n_finite"),
                    "first_acquisition": payload.get("first_acquisition"),
                    "last_acquisition": payload.get("last_acquisition"),
                    "series": payload.get("series"),
                }
                if q_desc and "error" not in q_desc:
                    n["descriptor_distance"] = _descriptor_distance(q_desc, n_desc)
                    n["unit_note"] = (
                        "Descriptor comparison uses each product's native units after "
                        "first-finite referencing; cross-domain numeric magnitudes may differ "
                        "(e.g. cm vs mm). Embedding cosine is unit-agnostic to plot scale."
                    )
            except Exception as exc:  # noqa: BLE001
                n["series_error"] = str(exc)

    # Query cluster assignment
    centers_n = np.asarray(bundle["cluster_model"]["centers_norm"], dtype=np.float32)
    q_dots = (centers_n @ q_norm.reshape(-1)).astype(np.float64)
    q_cluster = int(np.argmax(q_dots))
    q_unusual = float(1.0 - q_dots[q_cluster])

    return {
        "query": {
            "product_id": product_id,
            "point_id": point_id,
            "corpus_id": q_corpus,
            "longitude": q_row.get("longitude"),
            "latitude": q_row.get("latitude"),
            "cluster_id": q_cluster,
            "unusual_distance_to_centroid": q_unusual,
            "descriptors": q_desc,
            "date_start": q_row.get("date_start") or (entry or {}).get("date_start"),
            "date_end": q_row.get("date_end") or (entry or {}).get("date_end"),
            "source_product": q_row.get("source_product"),
            "pca_color": q_row.get("pca_color"),
            "series_preview": {
                "native_unit": (q_series or {}).get("native_unit"),
                "n_epochs": (q_series or {}).get("n_epochs"),
                "n_finite": (q_series or {}).get("n_finite"),
                "first_acquisition": (q_series or {}).get("first_acquisition"),
                "last_acquisition": (q_series or {}).get("last_acquisition"),
                "series": (q_series or {}).get("series"),
            }
            if q_series
            else None,
        },
        "scope": scope,
        "k": k,
        "neighbors": neighbors,
        "caveat": (
            "Embedding similarity indicates nearby learned temporal representations. "
            "It does not necessarily imply identical physical motion, mechanism, or causation. "
            "Observation periods, referencing, source units, and sampling differ across products."
        ),
        "index": {
            "sample_count": meta.get("sample_count"),
            "metric": meta.get("similarity_metric"),
            "selected_k": meta.get("selected_k"),
        },
    }


def get_cluster_summary(cluster_id: int, settings: Settings | None = None) -> Dict[str, Any]:
    bundle = get_bundle(settings)
    key = str(int(cluster_id))
    summaries = bundle["summaries"]
    if key not in summaries:
        raise KeyError(cluster_id)
    out = dict(summaries[key])
    out["global_meta"] = {
        "selected_k": bundle["meta"].get("selected_k"),
        "sample_count": bundle["meta"].get("sample_count"),
        "selection_rationale": bundle["meta"].get("selection_rationale"),
    }
    return out


def list_clusters(settings: Settings | None = None) -> Dict[str, Any]:
    bundle = get_bundle(settings)
    items = [bundle["summaries"][k] for k in sorted(bundle["summaries"], key=lambda x: int(x))]
    return {
        "selected_k": bundle["meta"].get("selected_k"),
        "selection_rationale": bundle["meta"].get("selection_rationale"),
        "kmeans_candidates": bundle["meta"].get("kmeans"),
        "clusters": items,
    }
