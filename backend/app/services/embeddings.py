"""Read-only access to local InFORM global embedding HDF5 archives and derived PCA viz."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import h5py
import numpy as np

from ..config import Settings, get_settings

REQUIRED_DATASETS = ("embedding", "point_id", "longitude", "latitude", "valid_fraction")


def find_manifest(embeddings_root: Path, source_relpath: str) -> Path | None:
    """Map source relative NetCDF path to exporter output directory + manifest.json."""
    stem_dir = embeddings_root / Path(source_relpath).with_suffix("")
    manifest = stem_dir / "manifest.json"
    if manifest.is_file():
        return manifest
    return None


def load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_part_schema(part_path: Path) -> Dict[str, Any]:
    with h5py.File(part_path, "r") as f:
        missing = [name for name in REQUIRED_DATASETS if name not in f]
        if missing:
            raise KeyError(f"{part_path}: missing datasets {missing}")
        emb = f["embedding"]
        n = emb.shape[0]
        info = {
            "path": str(part_path),
            "n_rows": int(n),
            "embedding_shape": list(emb.shape),
            "embedding_dtype": str(emb.dtype),
            "attrs": {k: _decode(v) for k, v in f.attrs.items()},
        }
        for name in REQUIRED_DATASETS:
            if f[name].shape[0] != n:
                raise ValueError(f"{part_path}: dataset {name} length mismatch")
        if len(emb.shape) != 2 or emb.shape[1] != 128:
            raise ValueError(f"{part_path}: expected (N,128) embedding, got {emb.shape}")
        return info


def _decode(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.generic):
        return v.item()
    return v


def lookup_embedding_row(
    part_path: Path,
    point_id: int,
    *,
    include_vector: bool = False,
) -> Optional[Dict[str, Any]]:
    """Find a single point_id in one part file. Returns None if absent."""
    with h5py.File(part_path, "r") as f:
        ids = np.asarray(f["point_id"][:], dtype=np.int64)
        hits = np.flatnonzero(ids == point_id)
        if hits.size == 0:
            return None
        i = int(hits[0])
        out: Dict[str, Any] = {
            "point_id": int(f["point_id"][i]),
            "longitude": float(f["longitude"][i]),
            "latitude": float(f["latitude"][i]),
            "valid_fraction": float(f["valid_fraction"][i]),
            "embedding_dim": int(f["embedding"].shape[1]),
            "embedding_dtype": str(f["embedding"].dtype),
            "date_start": _decode(f.attrs.get("date_start")),
            "date_end": _decode(f.attrs.get("date_end")),
            "checkpoint_sha256": _decode(f.attrs.get("checkpoint_sha256")),
            "source_product": _decode(f.attrs.get("source_product")),
            "has_embedding": True,
            "part_path": str(part_path),
            "row_index": i,
        }
        if include_vector:
            out["embedding"] = np.asarray(f["embedding"][i], dtype=np.float32).tolist()
        return out


def summarize_embeddings_root(embeddings_root: Path | None) -> Dict[str, Any]:
    if not embeddings_root or not Path(embeddings_root).is_dir():
        return {
            "available": False,
            "manifest_count": 0,
            "exported_rows_sum": 0,
            "note": "EMBEDDINGS_ROOT not configured or missing on this workstation.",
        }
    root = Path(embeddings_root)
    manifests = list(root.rglob("manifest.json"))
    complete = 0
    rows = 0
    corpora: Dict[str, int] = {}
    for mpath in manifests:
        try:
            man = load_manifest(mpath)
            complete += 1
            rows += int(man.get("exported_rows") or 0)
            corp = str(man.get("corpus") or "unknown")
            corpora[corp] = corpora.get(corp, 0) + 1
        except Exception:
            continue
    return {
        "available": True,
        "manifest_count": complete,
        "exported_rows_sum": rows,
        "root": str(root),
        "corpora_product_counts": corpora,
        "schema": "inform-global-embeddings-hdf5-v0.4",
        "note": "Live local archive scan of manifest.json files (read-only).",
    }


def index_manifests_by_source(embeddings_root: Path | None) -> Dict[str, Dict[str, Any]]:
    """Map source_product (relative) → manifest dict."""
    out: Dict[str, Dict[str, Any]] = {}
    if not embeddings_root or not Path(embeddings_root).is_dir():
        return out
    for mpath in Path(embeddings_root).rglob("manifest.json"):
        try:
            man = load_manifest(mpath)
        except Exception:
            continue
        key = man.get("source_product") or str(mpath.parent.relative_to(embeddings_root))
        man["_manifest_path"] = str(mpath)
        man["_product_dir"] = str(mpath.parent)
        out[str(key)] = man
    return out


def match_manifest_for_product(
    emb_index: Dict[str, Dict[str, Any]],
    *,
    source_relpath: Optional[str],
    dataset: Optional[str],
    source_file: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Join local catalog products to ARC-style embedding source_product keys."""
    if not emb_index:
        return None
    candidates: List[str] = []
    if source_relpath:
        candidates.append(source_relpath)
        candidates.append(str(Path(source_relpath).with_suffix("")))
        candidates.append(Path(source_relpath).name)
        candidates.append(Path(source_relpath).stem)
    if source_file:
        candidates.append(Path(source_file).name)
        candidates.append(Path(source_file).stem)
    if dataset:
        candidates.append(dataset)

    for c in candidates:
        if c in emb_index:
            return emb_index[c]
    # Basename / stem scan (local Data/ layout ≠ ARC directory names).
    stems = set()
    names = set()
    if source_relpath:
        stems.add(Path(source_relpath).stem)
        names.add(Path(source_relpath).name)
    if source_file:
        stems.add(Path(source_file).stem)
        names.add(Path(source_file).name)
    if dataset:
        stems.add(dataset)
    for k, v in emb_index.items():
        pk = Path(k)
        if pk.stem in stems or pk.name in names:
            return v
    return None


def stride_sample_part(
    part_path: Path,
    n_sample: int,
    *,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stride sample from one HDF5 part (slice I/O; no fancy indexing)."""
    rng = np.random.default_rng(seed)
    with h5py.File(part_path, "r") as f:
        n = int(f["embedding"].shape[0])
        if n <= 0:
            return (
                np.zeros((0, 128), dtype=np.float32),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float32),
            )
        take = min(int(n_sample), n)
        if take == n:
            sl: Union[slice, Any] = slice(0, n)
        else:
            step = max(1, n // take)
            # Seeded phase offset within one stride so products don't share the same rows.
            offset = int(rng.integers(0, step))
            # Cap length so we request ~take rows.
            stop = min(n, offset + step * take)
            sl = slice(offset, stop, step)

        emb = np.asarray(f["embedding"][sl], dtype=np.float32)
        pid = np.asarray(f["point_id"][sl], dtype=np.int64)
        lon = np.asarray(f["longitude"][sl], dtype=np.float64)
        lat = np.asarray(f["latitude"][sl], dtype=np.float64)
        vf = np.asarray(f["valid_fraction"][sl], dtype=np.float32)
        if emb.shape[0] > take:
            emb = emb[:take]
            pid = pid[:take]
            lon = lon[:take]
            lat = lat[:take]
            vf = vf[:take]
        return emb, pid, lon, lat, vf


def fit_pca(x: np.ndarray, n_components: int = 3) -> Dict[str, np.ndarray]:
    """PCA via SVD (no sklearn dependency). x shape (N, D)."""
    if x.ndim != 2 or x.shape[0] < n_components:
        raise ValueError(f"Need at least {n_components} samples for PCA, got {x.shape}")
    mean = x.mean(axis=0)
    xc = x - mean
    # Economy SVD on centered data
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    components = vt[:n_components]
    # Explained variance from singular values
    n = x.shape[0]
    eig = (s**2) / max(n - 1, 1)
    explained = eig[:n_components]
    explained_ratio = explained / max(float(eig.sum()), 1e-12)
    return {
        "mean": mean.astype(np.float64),
        "components": components.astype(np.float64),
        "explained_variance": explained.astype(np.float64),
        "explained_variance_ratio": explained_ratio.astype(np.float64),
    }


def project_pca(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (x - mean) @ components.T


def pca_to_rgb(
    pcs: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Map first 3 PCs to RGB in [0,1] using fixed percentile bounds."""
    if pcs.ndim == 1:
        pcs = pcs.reshape(1, -1)
    rgb = np.empty((pcs.shape[0], 3), dtype=np.float64)
    for i in range(3):
        span = max(float(hi[i] - lo[i]), 1e-9)
        rgb[:, i] = np.clip((pcs[:, i] - lo[i]) / span, 0.0, 1.0)
    return rgb


def rgb_to_hex(rgb: Iterable[float]) -> str:
    vals = [int(round(max(0.0, min(1.0, float(c))) * 255)) for c in rgb]
    return f"#{vals[0]:02x}{vals[1]:02x}{vals[2]:02x}"


class PcaModel:
    def __init__(self, path: Path):
        data = np.load(path)
        self.mean = np.asarray(data["mean"], dtype=np.float64)
        self.components = np.asarray(data["components"], dtype=np.float64)
        self.pc_lo = np.asarray(data["pc_lo"], dtype=np.float64)
        self.pc_hi = np.asarray(data["pc_hi"], dtype=np.float64)
        self.explained_variance_ratio = np.asarray(
            data.get("explained_variance_ratio", np.zeros(3)), dtype=np.float64
        )
        if "sample_count" in data:
            sc = np.asarray(data["sample_count"]).reshape(-1)
            self.sample_count = int(sc[0]) if sc.size else 0
        else:
            self.sample_count = 0
        self.path = path

    def transform(self, x: np.ndarray) -> np.ndarray:
        return project_pca(np.asarray(x, dtype=np.float64), self.mean, self.components)

    def colors(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pcs = self.transform(x)
        rgb = pca_to_rgb(pcs, self.pc_lo, self.pc_hi)
        return pcs, rgb


@lru_cache
def _load_pca_cached(path: str) -> PcaModel:
    return PcaModel(Path(path))


@lru_cache
def _load_index_cached(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clear_embedding_caches() -> None:
    _load_pca_cached.cache_clear()
    _load_index_cached.cache_clear()


def load_pca_model(settings: Settings | None = None) -> Optional[PcaModel]:
    settings = settings or get_settings()
    path = settings.embedding_pca_path
    if not path.is_file():
        return None
    return _load_pca_cached(str(path.resolve()))


def load_embedding_index(settings: Settings | None = None) -> Optional[Dict[str, Any]]:
    settings = settings or get_settings()
    path = settings.embedding_index_path
    if not path.is_file():
        return None
    return _load_index_cached(str(path.resolve()))


def product_entry(index: Dict[str, Any], product_id: str) -> Optional[Dict[str, Any]]:
    products = index.get("products") or {}
    return products.get(product_id)


def lookup_point_embedding(
    product_id: str,
    point_id: int,
    *,
    include_vector: bool = False,
    settings: Settings | None = None,
) -> Optional[Dict[str, Any]]:
    """Lazy lookup of one embedded point across a product's part files."""
    settings = settings or get_settings()
    index = load_embedding_index(settings)
    if not index:
        return None
    entry = product_entry(index, product_id)
    if not entry:
        return None
    root = Path(settings.embeddings_root) if settings.embeddings_root else None
    if not root:
        return None
    product_dir = Path(entry["product_dir"])
    for part in entry.get("parts") or []:
        part_path = product_dir / part["file"]
        if not part_path.is_file():
            continue
        row = lookup_embedding_row(part_path, point_id, include_vector=include_vector)
        if row is None:
            continue
        row["product_id"] = product_id
        row["corpus_id"] = entry.get("corpus_id")
        row["source_product"] = entry.get("source_product")
        row["date_start"] = entry.get("date_start")
        row["date_end"] = entry.get("date_end")
        pca = load_pca_model(settings)
        if pca is not None:
            if include_vector and "embedding" in row:
                vec = np.asarray(row["embedding"], dtype=np.float32).reshape(1, -1)
            else:
                with h5py.File(part_path, "r") as f:
                    vec = np.asarray(f["embedding"][row["row_index"]], dtype=np.float32).reshape(1, -1)
            pcs, rgb = pca.colors(vec)
            row["pca"] = {
                "pc1": float(pcs[0, 0]),
                "pc2": float(pcs[0, 1]),
                "pc3": float(pcs[0, 2]),
            }
            row["pca_rgb"] = [float(c) for c in rgb[0]]
            row["pca_color"] = rgb_to_hex(rgb[0])
            row["pca_explained_variance_ratio"] = [
                float(x) for x in pca.explained_variance_ratio.tolist()
            ]
        return row
    return None


def sample_embeddings_in_bbox(
    *,
    west: float,
    south: float,
    east: float,
    north: float,
    product_id: Optional[str] = None,
    corpus_id: Optional[str] = None,
    limit: int = 2000,
    settings: Settings | None = None,
) -> Dict[str, Any]:
    """
    Lazy geographic sample from precomputed embedding point samples (preferred)
    or, for a single product, directly from HDF5 parts.
    Never streams the full 574M archive.
    """
    settings = settings or get_settings()
    limit = max(1, min(int(limit), 8000))
    samples_path = settings.embedding_samples_path
    features: List[Dict[str, Any]] = []

    if samples_path.is_file():
        with samples_path.open("r", encoding="utf-8") as f:
            gj = json.load(f)
        for feat in gj.get("features") or []:
            props = feat.get("properties") or {}
            if product_id and props.get("product_id") != product_id:
                continue
            if corpus_id and props.get("corpus_id") != corpus_id:
                continue
            coords = (feat.get("geometry") or {}).get("coordinates") or [None, None]
            lon, lat = coords[0], coords[1]
            if lon is None or lat is None:
                continue
            if not (west <= lon <= east and south <= lat <= north):
                continue
            features.append(feat)
            if len(features) >= limit:
                break
        return {
            "type": "FeatureCollection",
            "features": features,
            "meta": {
                "source": "precomputed_samples",
                "returned": len(features),
                "limit": limit,
                "bbox": [west, south, east, north],
            },
        }

    # Fallback: sample one selected product from HDF5 (bounded).
    if not product_id:
        return {
            "type": "FeatureCollection",
            "features": [],
            "meta": {
                "source": "none",
                "note": "Run pipelines/build_embedding_viz.py to precompute samples.",
            },
        }

    index = load_embedding_index(settings)
    pca = load_pca_model(settings)
    if not index or not pca:
        return {"type": "FeatureCollection", "features": [], "meta": {"source": "unavailable"}}
    entry = product_entry(index, product_id)
    if not entry:
        return {"type": "FeatureCollection", "features": [], "meta": {"source": "unknown_product"}}

    product_dir = Path(entry["product_dir"])
    per_part = max(50, limit // max(1, len(entry.get("parts") or [1])))
    for part in entry.get("parts") or []:
        part_path = product_dir / part["file"]
        if not part_path.is_file():
            continue
        emb, pid, lon, lat, vf = stride_sample_part(
            part_path, per_part, seed=hash(product_id) % (2**31 - 1)
        )
        if emb.size == 0:
            continue
        mask = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
        if not np.any(mask):
            continue
        emb, pid, lon, lat, vf = emb[mask], pid[mask], lon[mask], lat[mask], vf[mask]
        pcs, rgb = pca.colors(emb)
        for i in range(emb.shape[0]):
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(lon[i]), float(lat[i])]},
                    "properties": {
                        "product_id": product_id,
                        "corpus_id": entry.get("corpus_id"),
                        "point_id": int(pid[i]),
                        "valid_fraction": float(vf[i]),
                        "pc1": float(pcs[i, 0]),
                        "pc2": float(pcs[i, 1]),
                        "pc3": float(pcs[i, 2]),
                        "pca_color": rgb_to_hex(rgb[i]),
                    },
                }
            )
            if len(features) >= limit:
                break
        if len(features) >= limit:
            break

    return {
        "type": "FeatureCollection",
        "features": features,
        "meta": {
            "source": "hdf5_lazy",
            "returned": len(features),
            "limit": limit,
            "bbox": [west, south, east, north],
        },
    }
