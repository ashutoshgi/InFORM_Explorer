#!/usr/bin/env python3
"""Upload the InFORM Float16 embedding archive to a Hugging Face Dataset repo.

Does not upload unless --dry-run is omitted and the user is logged in.
Keeps the on-disk folder layout so EMBEDDINGS_ROOT can point at the download.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

EXPLORER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = (
    EXPLORER_ROOT.parent / "Results" / "InFORM_Global_Embeddings_F16_v0.4"
).resolve()
CARD_SRC = EXPLORER_ROOT / "docs" / "hf_dataset_card_TEMPLATE.md"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        required=True,
        help="e.g. YOUR_USERNAME/inform-global-embeddings-f16-v0.4",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Local embedding archive root (default: Results/InFORM_Global_Embeddings_F16_v0.4)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the dataset as private if it does not exist yet",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print plan; do not create repo or upload",
    )
    parser.add_argument(
        "--include-card",
        action="store_true",
        default=True,
        help="Upload docs/hf_dataset_card_TEMPLATE.md as README.md (default: on)",
    )
    args = parser.parse_args()

    archive: Path = args.archive.resolve()
    if not archive.is_dir():
        print(f"Archive not found: {archive}", file=sys.stderr)
        return 1
    if not (archive / "source_inventory.csv").is_file():
        print(
            f"Expected source_inventory.csv under {archive}",
            file=sys.stderr,
        )
        return 1

    n_h5 = sum(1 for _ in archive.rglob("*.h5"))
    n_json = sum(1 for _ in archive.rglob("*.json"))
    bytes_total = sum(p.stat().st_size for p in archive.rglob("*") if p.is_file())
    print(f"Archive: {archive}")
    print(f"  .h5 files:   {n_h5}")
    print(f"  .json files: {n_json}")
    print(f"  total size:  {bytes_total / 1e9:.2f} GB")
    print(f"Repo:          {args.repo_id}")
    print(f"Private create:{args.private}")

    if args.dry_run:
        print("Dry-run only — no upload.")
        if CARD_SRC.is_file():
            print(f"Would also upload dataset card from {CARD_SRC}")
        return 0

    try:
        from huggingface_hub import HfApi, login
    except ImportError:
        print(
            'Install the Hub client first: pip install -U "huggingface_hub[cli]"',
            file=sys.stderr,
        )
        return 1

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
    else:
        # Uses cached token from `huggingface-cli login` if present.
        login(add_to_git_credential=False)

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )

    if args.include_card and CARD_SRC.is_file():
        print(f"Uploading dataset card → README.md")
        api.upload_file(
            path_or_fileobj=str(CARD_SRC),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="dataset",
        )

    print("Uploading archive folder (resumable)…")
    api.upload_folder(
        folder_path=str(archive),
        repo_id=args.repo_id,
        repo_type="dataset",
        # Ignore workstation junk if any appear later.
        ignore_patterns=[".DS_Store", "**/.*", "**/*.tmp"],
    )
    print(f"Done. Dataset URL: https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
