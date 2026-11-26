# Sharing InFORM Explorer + embeddings with your advisor

You do **not** have to make everything public. Choose based on comfort and whether your advisor will create free accounts.

## Short answer

| What you share | Advisor has no GitHub/HF account | Advisor creates free accounts |
|---|---|---|
| **Explorer code** | Email/Drive a zip of the repo, **or** make the GitHub repo **public** (open link, no login) | Keep **private** and send a collaborator invite |
| **Embeddings (~106 GB)** | Make the HF dataset **public**, **or** share via VT/Google Drive/OneDrive | Keep **private** and add them as a HF dataset collaborator |
| **Hosted map** | Send https://inform-explorer.pages.dev/ — works with no account | Same |

**Recommendation for now:** keep Hugging Face **private** until data-release is approved; for the advisor, either (1) invite them after they create free accounts, or (2) send a short email with the Cloudflare link + a zip of the Explorer code + instructions. Make GitHub/HF public only when you and your advisor agree.

## Option A — No accounts (simplest for him)

1. Send an email with:
   - Live map: https://inform-explorer.pages.dev/
   - Explorer zip (this repository, without `.venv` / Node modules)
   - Note that full inspection needs the embedding archive (~106 GB) and optionally NetCDF
2. If he wants embeddings without HF: use a university file share, not email.

## Option B — Free accounts + private repos (best control)

1. Advisor creates free accounts:
   - GitHub: https://github.com/signup  
   - Hugging Face: https://huggingface.co/join  
2. You invite him:
   - GitHub → repo **Settings → Collaborators**  
   - HF → dataset → **Settings → Collaborators** (or grant access)
3. Keep both **private** until publication is approved.

## Option C — Public links (zero friction)

- Public GitHub repo → anyone opens the URL  
- Public HF dataset → anyone can `hf download …`  
Only do this when the project is ready for open release.

## What each link is for

- **Cloudflare** — quick browser look at coverage / clusters (limited point histories)  
- **GitHub** — install and run the full Explorer locally  
- **Hugging Face** — download Float16 embeddings for local Explorer (`EMBEDDINGS_ROOT`)

## Suggested email blurb

```text
Subject: InFORM Explorer + embeddings (links)

Hi [Advisor],

Here are the current InFORM Explorer materials:

1) Browser map (no login): https://inform-explorer.pages.dev/
2) Code (local app): [GitHub link or zip]
3) Embeddings archive (~106 GB, Float16): https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1
   (currently private — I can invite you, or we can use a VT share)

The hosted map is a lightweight coverage browser. For full point histories and
nearest-neighbor search, the local Explorer + embeddings (and NetCDF if available)
match what I use on my workstation.

Happy to walk through it live.
```
