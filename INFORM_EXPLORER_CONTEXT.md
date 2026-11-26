# InFORM Explorer | Project context and implementation handoff

**Document date:** 2026-11-24  
**Status:** Development handoff for Cursor, not a claim that the Explorer already exists.  
**Primary goal:** Build a scientifically accurate, performant, interactive web application for exploring the global InFORM InSAR time-series archive, geographic coverage, learned embeddings, and actual observed displacement histories.

> **Cursor: Read this document before editing code.** Treat paths and outputs below as the latest *reported* state, not proof that a file currently exists on your filesystem. Inspect the real files and their metadata first. Do not modify original NetCDF products, trained checkpoints, or completed ARC embedding outputs.

## 1. Project identity and scientific purpose

- **Model name:** InFORM, *InSAR Foundation Model for Observation and Risk Monitoring*.
- **Core input:** Georeferenced line-of-sight (LOS) InSAR displacement time series with irregular acquisition times and observation-availability masks.
- **Model type:** Self-supervised Transformer trained on masked time-series reconstruction; the G2B/full variant produces a **128-dimensional embedding per input time-series window**. The reconstruction/forecasting pathway is distinct from the global embedding archive.
- **Target uses for the Explorer:** worldwide coverage inspection; source-product catalogs; interactive InSAR histories; representation projections/clusters; embedding similarity; scientifically honest attribution, dates, observation validity, and provenance.
- **Scientific constraints:** A nearby or embedding-similar time series does *not* automatically imply the same deformation mechanism, hazard class, or physical displacement. UMAP/PCA/clustering are derived analyses, not ground truth. Do not invent measured points or model performance.
- **Manuscript domains (display labels):** Urban; Coastal; Snow; Volcano; Earthquake; Arid subsidence; Multi-hazard; Continental mixed. Internal corpus identifiers differ (see table).

## 2. Computing environments and exact known paths

### 2.1 User's Ubuntu workstation

- Hostname: `geosvt00043937`, Ubuntu 24.04 LTS as last reported.
- **Local project root:** `/media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model`
- **Create the Explorer in:** `/media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model/InFORM_Explorer`
- **Local GitHub working directory:** `/media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model/InFORM_public_GitHub_v0.3`
- **Existing standalone release staging area (verify):** `/media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model/InFORM_release_v1.0`
- **Local source archives:** Generally under the project's `Data/` folder, but local folder names/layout may differ from ARC. Discover them, do not assume the ARC folders are mirrored exactly.
- Workstation has substantial RAM and storage, with a **NVIDIA T1000 4 GB GPU**. For small prototypes CPU is sufficient; large global reductions should run on ARC.
- Cursor can read/write local files and execute commands only under the user's approved local environment. ChatGPT conversations do **not** give direct workstation filesystem access.

### 2.2 Virginia Tech ARC

- Login host: `tinkercliffs1` (account `ashutosh22`).
- **ARC project root:** `/scratch/ashutosh22/InSAR_foundation_model`
- **ARC source data:** `/scratch/ashutosh22/InSAR_foundation_model/Data`
- **ARC embedding outputs:** `/scratch/ashutosh22/InSAR_foundation_model/Results/InFORM_Global_Embeddings_F16_v0.4`
- **ARC inventory CSV:** `/scratch/ashutosh22/InSAR_foundation_model/Results/InFORM_Global_Embeddings_F16_v0.4/source_inventory.csv`
- **ARC final pretrained checkpoint:** `/scratch/ashutosh22/InSAR_foundation_model/Results/FM_G2B/fm_g2b_best.pt`
- **ARC extraction scripts:** `/scratch/ashutosh22/InSAR_foundation_model/Programs/InFORM_ARC_global_embeddings_v0.4/`
- **ARC logs:** `/scratch/ashutosh22/InSAR_foundation_model/Logs/`
- Working module pattern on ARC:

```bash
module reset
module load PyTorch/2.1.2-foss-2023a
module load h5py/3.9.0-foss-2023a
```

- Production Slurm scripts used account `geoai_hazards`, partition `a100_normal_q`, 1 GPU/task, 8 CPUs, 48 GB RAM, 8-hour wall time. These are historical settings; do not submit new ARC work without user approval. ARC scratch data may require staging before local development.
- **Do not assume ARC `/scratch` is mounted on Ubuntu.** Use user-approved `scp`, SFTP/FileZilla, or a documented staging process to bring *small representative samples* to the workstation.

### 2.3 GitHub repository

- Core model repository: `https://github.com/ashutoshgi/InFORM` (previously private; check current visibility).
- The core repo contains `inform/`, `training/`, `scripts/`, `docs/`, `tests/`, examples, and model documentation. Inspect current checkout rather than assuming files have not changed.
- Useful files known from prior work: `training/train_inform.py`, `training/normalization_audit.py`, `scripts/extract_global_embeddings.py`, `docs/DATA_PROVENANCE.md`, `docs/GLOBAL_EMBEDDINGS.md`, and `docs/TRAINING.md`.
- **Keep the Explorer independent:** develop in `InFORM_Explorer/` locally. Do not commit the application to the core repository or publish private data without explicit approval.

## 3. Source archive inventory: eight exact pretraining corpora

The **ARC** inventory builder is `Programs/InFORM_ARC_global_embeddings_v0.4/build_inventory.py`. It recursively finds `.nc` and `.nc4` inside the eight listed directories and assigns a zero-based `task_id`. The 2026-11-23 inventory contained **1,661 NetCDF source products**.

| Internal corpus | Display domain | ARC directory within `Data/` | NetCDF count | Reported input/source units |
|---|---|---|---:|---|
| `Urban` | Urban | `Urban_NetCDF` | 29 | WabInSAR `R_TS_den`, native **cm** |
| `Delta` | Coastal | `Delta_NetCDF` | 76 | WabInSAR `R_TS_den`, native **cm** |
| `Snow` | Snow | `Snow_NetCDF` | 68 | WabInSAR `R_TS_den`, native **cm** |
| `Galapagos` | Volcano | `Galapagos_NetCDF` | 1 | mm in NetCDF attributes |
| `Ganzi_Yushu` | Earthquake | `Ganzi_Yushu_NetCDF` | 16 | mm in NetCDF attributes |
| `Arabia_Yemen_Oman` | Arid subsidence | `Arabia_Yemen_Oman_NetCDF` | 10 | mm in NetCDF attributes |
| `COMET_AHB` | Multi-hazard | `COMET_AHB_NetCDF` | 885 | LiCSBAS `cum.h5` normally mm; NetCDF may label `source_unit`, **confirm provenance** |
| `EGMS` | Continental mixed | `EGMS_Europe_NetCDF` | 576 | mm in NetCDF attributes |

**Not automatically part of the eight-corpus pretraining archive:** `Cascadia_NetCDF`, `FLATSIM_CHILE_NetCDF`, `Downstream_NetCDF`, `Ridgecrest_fullres`, `Coastal_NetCDF_mm`, `Alaska_infra_priority`. Treat these as distinct test/downstream/other collections until provenance is confirmed. Do not merge their results with the global training-coverage map or counts.

The complete eligibility-screened research archive was reported as **574,936,881 measurement-point records**. This is a scientific archive count, not an assertion that every record was trained in each epoch, is unique across tracks, or appears as an exported embedding.

## 4. Verified model and checkpoint identity

- Final G2B / full InFORM checkpoint: **epoch 25**, 128-D latent embeddings, 256-D Transformer hidden states, 6 encoder layers, 8 attention heads, feed-forward dimension 1024, approximately 4.91 million parameters.
- Checkpoint SHA-256: `d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4`.
- Robust normalization from checkpoint: `center = -0.1336101070046425`, `scale = 7.046032404635846`, clipping absolute value 10. The exact `clip_abs` and temporal-feature periods should be confirmed by reading the active checkpoint and corresponding implementation.
- Original training reader rereferences each series by subtracting the **first finite observation within the selected window**, then computes `(x - center)/scale`, clips where configured, and zero-fills missing input values while preserving observation mask.
- Training has stochastic window selection and possible cadence thinning; the **global export** policy is intentionally different and deterministic (see next section).
- Original G2B training reader in the repository did **not** apply per-corpus physical unit conversion to the loaded NetCDF numerical values. Therefore the existing epoch-25 checkpoint appears to reflect **mixed original numeric units**, including WabInSAR cm and other products mm. For its current published/reproducible embeddings, do **not** silently convert WabInSAR cm to mm before inference; document this as a known scientific limitation requiring separate assessment and possibly retraining. For user-facing displacement graphs, show *physical unit* labels correctly, or explicitly convert plotted values for cross-source comparison with an explained scale factor. **Never confuse plot conversion with checkpoint input scaling.**
- A separate lite/G2A checkpoint exists with 64-D embeddings and 128-D hidden states, but **the global archive uses G2B's 128-D embeddings**. Do not mix them.
- The original and portable model were parity-tested on a synthetic input with zero reported output differences. This is not proof that all external data formats are normalized identically.

## 5. Embedding extraction code and exact ARC behavior

### 5.1 Actual programs

Within `Programs/InFORM_ARC_global_embeddings_v0.4/`:

- `build_inventory.py`: builds the eight-corpus `source_inventory.csv`.
- `extract_embeddings_arc.py`: original v0.4 exporter, initially rejected missing or placeholder units.
- `extract_embeddings_arc_v041.py`: corrected v0.4.1 exporter, accepts corpus-aware native unit annotations **without modifying the input numerical values**.
- `run_embeddings_gpu.slurm`: original GPU array launcher.
- `run_embeddings_gpu_offset.slurm`: adjusted original launcher used to map array index into higher `task_id` values.
- `run_embeddings_retry_gpu.slurm`: corrected GPU array launcher invoking v0.4.1.
- `audit_embeddings.py`: audits completed outputs and vector shapes.
- `inform/model.py`, `inform/features.py`: matching model and feature preprocessing code used by ARC exporter.
- `README_ARC.md`, `README_RETRY.md`: instructions.

Scripts are **not** part of the Explorer implementation. Explorer should consume completed outputs and metadata, not rerun the large Transformer on each user map click.

### 5.2 Inventory CSV schema

`source_inventory.csv` columns:

```text
task_id,corpus,source_relpath,file_bytes
```

Example source relative paths: `Galapagos_NetCDF/Galapagos_T128_shard_0001.nc` and `Ganzi_Yushu_NetCDF/T004D_shard_0001.nc`.

### 5.3 Deterministic embedding window policy

The v0.4.1 exporter uses the **latest available approximately four-year acquisition window** of each source product. If the complete source history is shorter, it uses the **full available history**, provided at least **24 selected acquisition epochs** remain. It does not interpolate. It keeps each point when selected-window finite-observation fraction is at least **0.90** and coordinates are finite. It outputs **at most one embedding per eligible source-point record**. Source point indices are local to an individual NetCDF file, not global IDs.

This is an **export convention**, not necessarily a physically optimal period or the random window drawn during training. Every point in a product shares a selected `date_start`, `date_end`, and `window_epochs` (but can have different missing data). The value of an embedding depends on the selected temporal window.

Default GPU inference uses Float32 computations; results are checked for finite values and stored as **Float16**, not as Float16 model inputs. HDF5 datasets use **GZIP level 4 plus shuffle**, with up to 500,000 embedding rows per part, model batch size 512, and output files under the source-derived directory.

### 5.4 Actual output directory layout

The exporter constructs output directory from `output_root / Path(source_relpath).with_suffix('')`. Thus, retaining all nested source folders, examples are:

```text
Results/InFORM_Global_Embeddings_F16_v0.4/
  source_inventory.csv
  Galapagos_NetCDF/
    Galapagos_T128_shard_0001/
      part_00000.h5
      part_00001.h5
      manifest.json
  Ganzi_Yushu_NetCDF/
    T004D_shard_0001/
      part_00000.h5
      ...
      manifest.json
  EGMS_Europe_NetCDF/
    signature_.../
      egms_..._shard_0001/
        part_00000.h5
        manifest.json
```

**Illustrative folder hierarchy only** for the nested EGMS path. Cursor must enumerate actual outputs. `manifest.json` is written *last*, after the part files. There may also be `.partial` files for interrupted tasks; they are **not** complete output datasets.

### 5.5 Exact HDF5 datasets (verified from exporter source)

Each `part_XXXXX.h5` contains top-level aligned datasets:

| Dataset | Shape | Stored dtype | Meaning |
|---|---|---|---|
| `embedding` | `(N, 128)` | `float16` | Frozen InFORM G2B representation of the selected time window |
| `point_id` | `(N,)` | `int64` | Zero-based point index in source NetCDF product |
| `longitude` | `(N,)` | `float64` | Longitude in geographic degrees |
| `latitude` | `(N,)` | `float64` | Latitude in geographic degrees |
| `valid_fraction` | `(N,)` | `float16` | Fraction of finite observations in selected time window |

All datasets are chunked, compressed with GZIP and shuffle. The HDF5 root attributes include `source_product`, `checkpoint_sha256`, `date_start`, `date_end`, and `temporal_policy`. These are not GeoParquet files or spatial indices. Coordinates can be used to build geographic Point geometries, but do not assume CRS without examining source attributes; likely geographic lon/lat and should be explicitly validated.

### 5.6 `manifest.json` fields (actual v0.4.1)

Read a real manifest before coding against its schema. Expected fields include:

```text
schema, source_product, corpus,
checkpoint_sha256, checkpoint_epoch,
embedding_dimension, embedding_dtype, compute_dtype,
date_start, date_end, temporal_policy, window_years_requested,
minimum_valid_fraction,
source_displacement_unit,
source_unit_variable_attribute,
source_unit_global_attribute,
source_unit_evidence,
applied_scale_to_input, input_scaling_policy,
source_points, source_epochs, window_epochs, storage,
parts, exported_rows
```

The `parts` array gives file name, row count, byte count, and SHA-256. **Original v0.4 manifests may lack the additional source unit fields**, so build a tolerant reader that supports both formats. Honor the checkpoint hash and never combine rows from different checkpoints without explicit labeling. Confirm the manifest, its parts, and relevant hashes before calling an output complete.

## 6. Source NetCDF structure and history lookup

The sources are HDF5-backed NetCDF4. Common datasets are:

- `time`: `(T,)`, integer day offsets since `1970-01-01`, strictly increasing.
- `longitude`, `latitude`: `(P,)`, point coordinates.
- `displacement`: either `(P,T)` **or** `(T,P)`, `float32`, NaNs for missing observations.
- Optional quality/geometry variables may include `incidence_angle`, `azimuth_angle`, `temporal_coherence`, `height`, `relative_orbit`, masks, etc.; availability differs among corpora.
- Read only the requested `point_id` and time axis, taking the detected orientation into account. Use HDF5 slicing; do not load full multi-million-point arrays per click.

**Verified examples from an ARC inspection:**

| File | Displacement shape | Other observations |
|---|---|---|
| `Urban_NetCDF/Abuja.nc` | `(96, 1,799,458)`, time × point | WabInSAR `R_TS_den`; source cm; no explicit `units` attribute |
| `Delta_NetCDF/Yangtze_ASC_171.nc` | `(173, 2,401,377)`, time × point | WabInSAR cm; no explicit `units` attribute |
| `Snow_NetCDF/ASC_P50_F187.nc` | `(33, 213,185)`, time × point | WabInSAR cm, short history |
| `Galapagos_NetCDF/Galapagos_T128_shard_0001.nc` | `(734,631, 98)`, point × time | MintPy-derived, mm |
| `COMET_AHB_NetCDF/001A_04784_201818_shard_0001.nc` | `(86,723, 379)`, point × time | `units=source_unit`; LiCSBAS cumulative displacement, likely mm |
| `EGMS_Europe_NetCDF/signature_00210ad9008d8177/egms_00210ad9008d8177_shard_0001.nc` | `(257,583,175)`, point × time | EGMS L2B, mm |

**Time series retrieval sequence:** Given `source_product` from manifest and `point_id` from HDF5, open the exact corresponding source NetCDF, read time axis plus one displacement series, preserve NaNs and dates, return physical unit and viewing-geometry metadata if available. Provide a visible option for `raw source history` versus `selected embedding window`, and optionally `referenced-to-first-finite` values. Label differences clearly. This endpoint uses raw source observations; **do not attempt to decode raw displacement from 128-D embeddings**.

## 7. Last reported extraction status and operational history

**As of the audit shared on 2026-11-24** (this is a snapshot, not a live status):

| Corpus | Completed products | Exported embedding rows |
|---|---:|---:|
| Arabia_Yemen_Oman | 10 | 6,882,920 |
| COMET_AHB | 487 | 34,501,847 |
| Delta | 76 | 79,121,633 |
| EGMS | 576 | 270,938,196 |
| Galapagos | 1 | 734,631 |
| Ganzi_Yushu | 16 | 14,211,521 |
| Snow | 68 | 105,988,457 |
| Urban | 29 | 33,375,149 |
| **Total** | **1,263 / 1,661** | **545,754,354** |

The **398 outstanding COMET products** were covered by two additional accepted Slurm retry arrays, `8968940` and `8968941`, but their final status was **not yet verified** at the time of this handoff. Earlier 658 retry tasks (`8953233`, `8953234`, `8953235`, `8953236`) were reported `COMPLETED` and their checked logs showed no matching Python exceptions. **Do not hardcode the snapshot as current web app statistics.** Build a catalog directly from manifests and source inventory. The final total exported rows need not equal the 574,936,881 eligible archive count.

Legacy job IDs and submission history matter only for troubleshooting, not Explorer development. No new inference, training, or retry jobs should be launched as part of web app setup.

## 8. Explorer product requirements and interface

**Working name:** InFORM Explorer. Public-facing scientific atlas, initially run privately on the local workstation.

### 8.1 Minimum useful features (build these first)

1. **World map:** show actual source-product footprints or spatial coverage density aggregated at suitable geographic resolution. Render a geographic sample at high zoom, never all global points as one browser layer.
2. **Domain filters:** display domain names mapped from internal corpus IDs. Filter by corpus, source product, acquisition period, and available coverage.
3. **Catalog panel:** numbers of products, source points, exported embeddings, dates, and provenance. Distinguish source counts from exported point counts.
4. **Point inspection:** click a sampled map point to view original observed LOS displacement time series from its exact source NetCDF, including missing observations and native/converted display units; highlight the embedding window.
5. **Embedding information:** show a selected point's vector availability, source/checkpoint identity, embedding dimension, window dates and quality fraction; do not display a fake 128-D plot without a well-defined analytic purpose.
6. **Clean design:** responsive desktop-first layout; professional light/dark scientific styles; accessible legends and scale controls; distinguish labels from data-derived conclusions.

### 8.2 Later capabilities

- One reproducible, global PCA projection trained on a stratified sample; reuse its fitted transform across all regions (not a separate PCA color mapping per tile). Make PCA RGB maps optional and explain that colors reflect representation components, not displacement magnitude.
- UMAP and clustering on a documented sample, with fixed seed, sampling plan, fitted model, parameter/version metadata. Treat clusters as exploratory.
- Approximate-nearest-neighbor similarity in 128-D, using a bounded or indexed server-side subset; compare cosine similarity and provide domain/product filters. Do not claim hazard identity.
- Derived maps from **actual** time-series quantities such as mean LOS velocity or quality metrics, with explicit estimators, units, and dates. Do not invent these from latent dimensions.
- Regional exports and downloads only after license and redistribution review.
- Optional verified reconstruction/forecast visualizations if separate prediction products are provided. The embedding archive alone is not a forecast archive.

## 9. Recommended technology and scale strategy

- **Frontend:** React + TypeScript + Vite; MapLibre GL JS for base map and geographic layers; optionally deck.gl for large spatial overlays; Plotly for scientific plots.
- **Backend:** Python FastAPI for metadata, point-history, embedding lookup and bounded query endpoints.
- **Storage / querying:** HDF5 source and embedding data remain authoritative for the pilot. Build precomputed **catalog JSON/Parquet** and map data such as GeoParquet or PMTiles; use DuckDB for efficient queries over Parquet. Do not require conversion of the entire global archive before the prototype.
- **Map performance:** Server/offline aggregation for low zoom levels; deterministic point sampling for high zoom; virtualized result lists; bounded API results; no unbounded geographic queries.
- **Preprocessing:** ARC is appropriate for full-archive PCA, tiles, density grids, and large conversions. Start with **two or three real, small sample products** staged locally and profile memory.
- **Public site:** static tile and catalog hosting may be inexpensive; live time-series endpoints require hosted backend access or precomputed/cached representative histories. Design for local-first use, avoid assuming ARC scratch is directly publicly accessible.
- **Privacy/rights:** Before publishing, verify redistribution conditions for each source and for derived embedding archives, plus suitable licenses and acknowledgments. The initial UI should be private or use approved derived aggregates.

Suggested layout:

```text
InFORM_Explorer/
  INFORM_EXPLORER_CONTEXT.md      # this file, maintained as source of truth
  README.md
  .env.example                    # configurable data locations, NO credentials
  frontend/                       # React/Vite/TypeScript app
  backend/                        # FastAPI app, services and schemas
  pipelines/                      # sample preparation, catalog, tiles, projections
  configs/                        # corpus mappings and display configuration
  tests/                          # schema, orientation, unit, catalog and API tests
  data/                            # small LOCAL test fixtures only, gitignored
    samples/
    derived/
  docs/                            # API contracts, design decisions, deployment
```

## 10. Scientific and engineering acceptance tests

- Verify at least one **time × point** WabInSAR file and one **point × time** MintPy, COMET or EGMS file.
- Verify date decoding from days since 1970-01-01; correctly plot missing values, never interpolate without a user-visible option.
- Verify cm and mm display units from reliable provenance. COMET `source_unit` requires explicit documentation of the LiCSBAS convention; do not infer from magnitude alone.
- Verify `point_id` maps back to the same original source NetCDF row/column and matching geographic coordinate, within tolerance.
- Verify `(N,128)` Float16 embedding shapes, valid fraction, source product and checkpoint hash.
- Verify products from different tracks or frames may overlap; don't treat coincident points as exact duplicates without provenance.
- Verify the map shows the correct pretraining domains and does not accidentally include downstream or held-out test regions as training coverage.
- Verify the backend never sends a full global embedding shard to the browser, and the UI doesn't freeze on a global map extent.
- Verify no attempt to write into `Data/`, `Results/FM_G2B/` or completed `Results/InFORM_Global_Embeddings_F16_v0.4/` from the Explorer.
- Validate catalog counts against per-product manifests, and report failures/partial outputs rather than silently dropping them.
- Use genuine sampled data; do not fabricate curves, points, site extents, metrics or hazard labels.

## 11. Recommended first Cursor assignment

> **Build Phase 1 of InFORM Explorer locally.** First inspect this context, verify the project paths, and discover a few representative NetCDF and embedding HDF5 files without altering them. Create a standalone `InFORM_Explorer/` project with a React/TypeScript/MapLibre frontend and FastAPI backend. Implement a real-source product catalog from `source_inventory.csv` plus completed `manifest.json` files, and generate a geographic coverage layer from small representative samples. Add domain filters, source-product metadata, and a point inspector backed by exact original NetCDF time-series slices. Use the `point_id` to source-file join and preserve cm/mm native units. Build automated tests for both displacement orientations and for actual output schema. Start with a small local sample; do not load 545M vectors into memory or submit any ARC jobs. Provide setup commands and screenshots of a working map. Make all data paths configurable in `.env` and document staging from ARC. Do not modify the core model GitHub repository or original data.

## 12. Commands for Cursor to run after confirming access

On workstation:

```bash
cd /media/ashutoshtiwari/disk1/Ashutosh/Projects/InSAR_foundation_model
mkdir -p InFORM_Explorer
ls -ld InFORM_Explorer
find Data -type f \( -name '*.nc' -o -name '*.nc4' \) | head -20
```

On ARC, **read-only** status and inspection if user permits ARC session:

```bash
cd /scratch/ashutosh22/InSAR_foundation_model
squeue -u "$USER"
module reset
module load h5py/3.9.0-foss-2023a
python Programs/InFORM_ARC_global_embeddings_v0.4/audit_embeddings.py \
  --output-root Results/InFORM_Global_Embeddings_F16_v0.4 --verify-shapes
find Results/InFORM_Global_Embeddings_F16_v0.4 -name manifest.json | head
```

**Safe working practice:** inspect file existence, structure, schemas and actual file sizes before copying. Stage only small sample NetCDFs/HDF5s to the workstation. Keep credentials, SSH keys, and unpublished raw datasets out of git.

## 13. Open questions that must not be guessed

- Did ARC jobs `8968940` and `8968941` finish successfully, and is the **final** product count now 1,661?
- Which files from `Data/` and `Results/` are physically mirrored on the local workstation?
- Can an approved hosting location serve any raw histories, embeddings, or only derived spatial summaries?
- Which physical reference and viewing-sign conventions should a cross-corpus plot use? Source value sign must not be changed without verification.
- Should public visitors see every point or only samples and density aggregates? This affects tiles, backend cost and redistribution rights.
- Where should the public deployment reside: a Virginia Tech service, public static hosting plus backend, or another approved infrastructure?
- Is the current epoch-25 checkpoint's mixed-native-unit preprocessing scientifically acceptable for final release, or will a unit-harmonized future model be trained? **Do not silently change the current model or relabel its data.**

---

**Maintenance:** Update this file when new ARC audits, path changes, finalized licensing decisions or verified dataset schemas supersede the snapshot. Preserve the distinction between verified facts and assumptions. The Explorer is a derived scientific application and must never alter the InFORM scientific archive as a side effect.
