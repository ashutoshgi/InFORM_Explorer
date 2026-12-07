# InFORM Explorer

Scientific atlas for InFORM InSAR pretraining coverage: map footprints, embedding overlays (PCA / clusters / unusualness), and point-level LOS histories from original NetCDF when available.

- **Hosted map (lightweight):** https://inform-explorer.pages.dev/
- **Embeddings (Float16 archive):** https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1

## What you need

| Goal | Need |
|---|---|
| Browse hosted coverage map | Just open the Cloudflare link |
| Run Explorer locally with clusters / similar points | This repo + HF embeddings download |
| Arbitrary NetCDF time series | Also a local `DATA_ROOT` with source NetCDF products |

## Quick start (local research app)

```bash
git clone <this-repo-url> InFORM_Explorer
cd InFORM_Explorer

python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -U huggingface_hub

# Download embeddings (~106 GB) — requires HF access if the dataset is private
hf download ashutoshgi/inform-global-embeddings_v1 \
  --repo-type dataset \
  --local-dir ./InFORM_Global_Embeddings_F16_v0.4

cp .env.example .env
# Edit .env: set EMBEDDINGS_ROOT to the folder above; set DATA_ROOT / FOOTPRINTS_GEOJSON if you have NetCDF

# Build / refresh derived layers (uses embeddings; NetCDF optional for histories)
python pipelines/build_catalog.py          # if footprints + inventory available
python pipelines/build_embedding_viz.py
python pipelines/build_embedding_analysis.py
python pipelines/enrich_product_labels.py  # optional human-readable names

# API
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Frontend (Node 20+):

```bash
cd frontend && npm install && npm run dev
```

Open http://127.0.0.1:5173


## Repo layout

```text
InFORM_Explorer/
  backend/          # FastAPI
  frontend/         # React + MapLibre + Plotly
  pipelines/        # catalog, embedding viz/analysis, public demo pack
  configs/
  docs/
  data/derived/     # local writable outputs (not the 99 GB archive)
  public_demo_site/ # static Cloudflare build (optional to regenerate)
```
