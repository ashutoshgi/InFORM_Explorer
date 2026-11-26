# Hugging Face setup (first time) — InFORM embeddings

This guide is for uploading the **~99 GB Float16 embedding archive** so others can download it and point InFORM Explorer at it. GitHub Pages hosts the **demo webpage**; Hugging Face hosts the **large scientific data**.

We will **not** upload anything until you explicitly approve.

## 1. Create a Hugging Face account

1. Open [https://huggingface.co/join](https://huggingface.co/join)
2. Sign up with email (or GitHub/Google if you prefer)
3. Confirm your email if asked
4. Pick a username carefully — it appears in dataset URLs  
   Your username: **ashutoshgi**  
Dataset (created, private): `https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1`

Optional but useful: complete the short profile so the account looks like a real research upload.

## 2. Create an access token (required for upload)

1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. **Create new token**
3. Name it e.g. `inform-embeddings-upload`
4. Permission: **Write** (needed to create/upload a dataset)
5. Copy the token once and store it somewhere safe (password manager)

On your workstation (do **not** commit the token):

```bash
# One-time login (stores token under ~/.cache/huggingface/)
# Note: newer huggingface_hub installs the CLI as `hf` (not `huggingface-cli`)
pip install -U huggingface_hub
hf auth login
# paste the token when prompted
```

Or:

```bash
export HF_TOKEN="hf_..."   # session only
```

## 3. Create an empty Dataset repo (web UI)

1. Go to [https://huggingface.co/new-dataset](https://huggingface.co/new-dataset)
2. Owner: your username
3. Dataset name: `inform-global-embeddings_v1` (already created)
4. License: choose what matches your project policy (ask coauthors if unsure)
5. Visibility: **Private** first is safest; switch to Public later when ready
6. Create the dataset

You should land on a mostly empty dataset page.

## 4. Upload the archive from this workstation

From `InFORM_Explorer/`:

```bash
source .venv/bin/activate
pip install -U "huggingface_hub[cli]"

# Dry-run (lists what would upload; does not upload)
python pipelines/upload_embeddings_to_hf.py \
  --repo-id ashutoshgi/inform-global-embeddings_v1 \
  --private \
  --dry-run

# Real upload (only after you approve)
python pipelines/upload_embeddings_to_hf.py \
  --repo-id ashutoshgi/inform-global-embeddings_v1 \
  --private
```

Expect a long upload (tens of GB). The script resumes if interrupted.

## 5. How others use it with InFORM Explorer

```bash
hf download ashutoshgi/inform-global-embeddings_v1 \
  --repo-type dataset \
  --local-dir /path/to/InFORM_Global_Embeddings_F16_v0.4

# In InFORM_Explorer/.env
EMBEDDINGS_ROOT=/path/to/InFORM_Global_Embeddings_F16_v0.4
```

Then run the local Explorer API + UI as usual.

## What goes where

| Asset | Where |
|---|---|
| Static demo website | GitHub Pages (small) |
| Float16 embeddings (~99 GB) | Hugging Face Dataset |
| Original NetCDF products | Usually **not** on HF unless separately licensed/approved |
| Model checkpoint | Separate HF **model** repo (optional, later) |

## Checklist before making the dataset public

- [ ] Dataset card (`README.md` on the HF repo) filled in
- [ ] License agreed with collaborators
- [ ] No workstation paths or private emails inside uploaded files
- [ ] Provenance: checkpoint hash, schema `inform-global-embeddings-hdf5-v0.4`
- [ ] Caveat: embeddings / clusters are **not** hazard labels

## What I need from you to proceed

Reply with:

1. Your Hugging Face **username** (after signup)
2. Preferred dataset name (or accept `inform-global-embeddings-f16-v0.4`)
3. **Private** first or **Public** immediately?
4. Explicit approval: “upload now” or “prepare only”

I will not upload until you say so.
