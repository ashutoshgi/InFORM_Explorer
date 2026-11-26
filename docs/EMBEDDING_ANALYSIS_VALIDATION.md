# Embedding analysis — scientific validation notes

**Date:** 2026-11-24  
**Checkpoint:** `d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4` (G2B/full, 128-D)  
**Archive:** `Results/InFORM_Global_Embeddings_F16_v0.4` — 1,661 products / 574,664,482 Float16 rows (read-only)

## Offline sample & models

- Balanced sample **N ≈ 47,984** across eight domains (Volcano/Galapagos floor retained: 2,832 points).
- Metric: cosine similarity via L2-normalized Euclidean `NearestNeighbors` (reusable index; not a full-archive scan).
- MiniBatchKMeans candidates **k ∈ {8, 12, 16}** (seed 42):

| k | Silhouette | Stability ARI (2 seeds) | Size balance (min/max) | Score |
|---:|---:|---:|---:|---:|
| 8 | 0.366 | 0.822 | 0.047 | **0.500** |
| 12 | 0.287 | 0.755 | 0.039 | 0.437 |
| 16 | 0.251 | 0.680 | 0.044 | 0.391 |

**Selected k = 8** (highest composite of silhouette, cross-seed ARI, and size balance). Cluster IDs remain numeric; no automatic hazard labels.

## Unusualness

- Definition: `1 − cosine(embedding, assigned centroid)`, percentile ranked **within cluster** on the analysis sample.
- UI labels this as **embedding unusualness**, not confirmed ground deformation or hazard probability.

## Similar points (verified)

Example query: `Galapagos::Galapagos_T128_shard_0001`, `point_id` from HDF5 sample (real NetCDF LOS returned beside neighbors).

- Scopes: same product / same domain / other domains / all.
- Neighbor payloads include cosine similarity, product id, acquisition window, native units, and descriptor Δ (net displacement, LOS velocity, variability, seasonal amplitude, abrupt change) after first-finite referencing.
- Caveat shown in UI: embedding proximity ≠ identical physical causation; periods/units/sampling differ.

## Derived artifacts (Explorer only)

Under `InFORM_Explorer/data/derived/analysis/`:

- `analysis_sample.npz`, `sample_rows.json`, `nn_index.joblib`
- `cluster_model.npz`, `cluster_summaries.json`, `cluster_map.geojson`
- `unusual_map.geojson`, `analysis_meta.json`

Original HDF5 archive and NetCDF products are not copied or modified.
