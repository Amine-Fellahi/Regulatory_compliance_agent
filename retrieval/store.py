"""Thin index store: <index_dir>/<LANG>/embeddings.npy + meta.jsonl (row-aligned)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_lang(index_dir: Path, lang: str, emb: np.ndarray, meta: list[dict]) -> None:
    d = Path(index_dir) / lang
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", emb)
    with open(d / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")


def load_lang(index_dir: Path, lang: str) -> tuple[np.ndarray, list[dict]]:
    d = Path(index_dir) / lang
    emb = np.load(d / "embeddings.npy")
    with open(d / "meta.jsonl", encoding="utf-8") as f:
        meta = [json.loads(l) for l in f]
    if len(meta) != emb.shape[0]:
        raise ValueError(f"{lang}: {len(meta)} meta rows vs {emb.shape[0]} vectors")
    return emb, meta
