---
license: mit
task_categories:
  - other
tags:
  - insar
  - remote-sensing
  - embeddings
  - foundation-model
  - inform
pretty_name: InFORM Global Embeddings (Float16, v0.4)
size_categories:
  - 100GB<n<1TB
---

# InFORM Global Embeddings (Float16, v0.4)

128-dimensional Float16 embeddings of InSAR displacement histories from the InFORM pretraining corpora.

> **Scientific caveat:** Nearby embeddings mean similar *learned temporal representations*. They do **not** imply shared physical mechanism or hazard.

## Contents

- Per-product folders with `manifest.json` + one or more `part_XXXXX.h5` shards
- Top-level `source_inventory.csv`
- Schema: `inform-global-embeddings-hdf5-v0.4`
- Embedding dimension: **128**, dtype: **float16**
- Storage: HDF5 with gzip+shuffle

Corpus folders (examples):

- `Urban_NetCDF/`
- `Delta_NetCDF/`
- `Snow_NetCDF/`
- `Galapagos_NetCDF/`
- `Ganzi_Yushu_NetCDF/`
- `Arabia_Yemen_Oman_NetCDF/`
- `COMET_AHB_NetCDF/`
- `EGMS_Europe_NetCDF/`

## Download

```bash
hf download ashutoshgi/inform-global-embeddings_v1 \
  --repo-type dataset \
  --local-dir ./InFORM_Global_Embeddings_F16_v0.4
```

## Use with InFORM Explorer

```bash
# InFORM_Explorer/.env
EMBEDDINGS_ROOT=/absolute/path/to/InFORM_Global_Embeddings_F16_v0.4
```

Then run the local Explorer API + UI. The static GitHub Pages demo does **not** include this archive.

## Provenance (fill in before public release)

- Checkpoint SHA256: `d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4`
- Checkpoint epoch: 25
- Export schema: `inform-global-embeddings-hdf5-v0.4`
- Approximate archive products / rows: see `source_inventory.csv` and product manifests

## License

**TODO before public release:** replace with the agreed license and any data-provider attribution (EGMS, COMET/LiCSAR, etc.).

## Citation

**TODO:** add paper / preprint citation when available.
