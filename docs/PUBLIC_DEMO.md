# Public demo capability audit

## Runs as a static website (precomputed JSON/GeoJSON)

- Global coverage footprints, product centers, domain aggregates
- Domain filters and product catalog (human-readable labels + shard groups)
- Embedding PCA 1° grid and product-mean overlays
- Cluster map and unusualness map (precomputed sample)
- Cluster legends / identifiers and explain text
- Selected real LOS displacement histories (curated from original NetCDF at pack-build time)

## Requires local NetCDF / HDF5 (research build only)

- Arbitrary point inspector reading source NetCDF
- Live similar-points / cosine NN over the Float16 archive
- Viewport embedding samples from HDF5
- Embedding point PCA lookup against the archive
- Full 0.25° embedding grid and dense sample layers (optional local assets)

## Policy

- Never substitute synthetic values for scientific observations.
- Public-demo clicks on non-curated points show an explicit limitation message.
- Deployment pack must not contain localhost, 127.0.0.1, absolute workstation paths, ARC filesystem paths, or private API endpoints.
- The ~99 GB embedding archive, original NetCDF corpora, checkpoints, and private scientific files stay outside `public_demo_site/`.
