# InFORM Explorer — Cloudflare Pages (static demo)

Self-contained static website (~20 MB). **Does not** include the ~99 GB embedding archive, NetCDF products, or checkpoints.

Embeddings (for local research use):  
https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1

## Rebuild (from InFORM_Explorer/)

```bash
source .venv/bin/activate
export PATH="$PWD/.tools/node/bin:$PATH"

python pipelines/enrich_product_labels.py
python pipelines/build_public_demo.py
cd frontend && npm run build:public-demo && cd ..
```

## Local preview

```bash
cd public_demo_site
python3 -m http.server 4173
```

## Deploy to Cloudflare Pages

### Option A — Direct upload (fastest, no git required)

1. Create a free Cloudflare account: https://dash.cloudflare.com/sign-up  
2. Open **Workers & Pages** → **Create** → **Pages** → **Upload assets**  
3. Project name e.g. `inform-explorer`  
4. Upload the **contents** of this folder (`index.html`, `assets/`, `data/`, `_redirects`, …)  
   — or zip the folder and upload the zip if the UI offers that  
5. Deploy. You get a URL like `https://inform-explorer.pages.dev`

### Option B — Wrangler CLI (from this machine)

```bash
export PATH="$PWD/.tools/node/bin:$PATH"
cd public_demo_site
npx wrangler pages project create inform-explorer   # once
npx wrangler login                                  # browser auth
npx wrangler pages deploy . --project-name=inform-explorer
```

### Option C — Git-connected Pages

Push only this folder (or a repo whose root is this build) to GitHub/GitLab, connect it in Cloudflare Pages, build command empty, output directory `/` (or the folder that contains `index.html`).

## After deploy — quick checks

- Light / Dark basemap  
- Domain filter + location search  
- Coverage / Clusters / Unusual / PCA  
- One curated history plot  
- Non-curated point shows limitation (no synthetic data)  
- About mentions HF embeddings dataset  

## Excluded from this pack

- Float16 archive (use Hugging Face)  
- Original NetCDF / checkpoints / `.env` / workstation paths  
