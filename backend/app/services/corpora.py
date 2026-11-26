"""Load corpus display configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

from ..config import get_settings


@lru_cache
def load_corpora_config(path: str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else get_settings().corpora_config
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def corpus_lookup() -> Dict[str, Dict[str, Any]]:
    return load_corpora_config()["corpora"]


def family_to_corpus() -> Dict[str, str]:
    return load_corpora_config()["family_to_corpus"]


def excluded_training_families() -> set[str]:
    return set(load_corpora_config().get("excluded_training_families") or [])


def resolve_corpus_id(family: str | None, path_hint: str | None = None) -> str | None:
    if family:
        mapped = family_to_corpus().get(family)
        if mapped:
            return mapped
    if not path_hint:
        return None
    hint = path_hint.replace("\\", "/")
    for corpus_id, meta in corpus_lookup().items():
        arc = meta.get("arc_directory")
        if arc and f"/{arc}/" in f"/{hint}/":
            return corpus_id
        for glob_pat in meta.get("local_globs") or []:
            root = glob_pat.split("/")[0]
            if f"/{root}/" in f"/{hint}/" or hint.startswith(f"{root}/"):
                return corpus_id
    return None
