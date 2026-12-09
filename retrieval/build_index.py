"""Build the index from data/chunks. Usage: python -m retrieval.build_index [--backend bge-m3] [--device cpu]"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embedders import get_embedder
from .store import save_lang

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks"
INDEX = ROOT / "data" / "index"
LANGS = ["EN", "FR"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_chunks(lang: str) -> tuple[list[dict], dict]:
    rows, files = [], {}
    for p in sorted(CHUNKS.glob(f"*/{lang}.jsonl")):
        files[str(p.relative_to(ROOT))] = sha256_file(p)
        with open(p, encoding="utf-8") as f:
            rows.extend(json.loads(l) for l in f if l.strip())
    rows.sort(key=lambda r: (r["framework"], r["chunk_id"]))  # deterministic row order
    keys = [(r["chunk_id"], r["lang"]) for r in rows]
    assert len(set(keys)) == len(keys), "duplicate (chunk_id, lang)"
    assert all(r["lang"] == lang for r in rows), "lang mismatch"
    return rows, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="bge-m3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    kw = {"device": a.device, "revision": a.revision, "batch_size": a.batch_size} \
        if a.backend == "bge-m3" else {}
    emb = get_embedder(a.backend, **kw)
    out = INDEX / emb.slug
    print(f"backend={emb.slug} device={getattr(emb, 'device', 'api')} -> {out}", flush=True)

    t0 = time.time()
    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedder": emb.describe(),
        "embedded_field": "embed_text",
        "normalized": True,
        "dtype": "float32",
        "python": platform.python_version(),
        "weights_note": "Model weights are NOT stored in data/index; they live in the HF cache "
                        "and are re-fetched by pinned revision hash.",
        "langs": {},
    }
    for lang in LANGS:
        rows, files = load_chunks(lang)
        texts = [r["embed_text"] for r in rows]
        lens = emb.token_lengths(texts)
        max_len = getattr(emb, "max_length", None)
        trunc = sum(1 for n in lens if max_len and n > max_len)
        t1 = time.time()
        # sort by length inside encode() is done by sentence-transformers; row order preserved
        vecs = emb.encode(texts)
        secs = time.time() - t1
        meta = []
        for r in rows:
            m = {k: v for k, v in r.items() if k != "embed_text"}
            meta.append(m)
        save_lang(out, lang, vecs, meta)
        manifest["langs"][lang] = {
            "n_chunks": len(rows),
            "by_framework": {fw: sum(1 for r in rows if r["framework"] == fw)
                             for fw in sorted({r["framework"] for r in rows})},
            "chunk_files_sha256": files,
            "embeddings_sha256": sha256_file(out / lang / "embeddings.npy"),
            "meta_sha256": sha256_file(out / lang / "meta.jsonl"),
            "embeddings_shape": list(vecs.shape),
            "token_len_max": max(lens), "token_len_mean": round(float(np.mean(lens)), 1),
            "truncated_count": trunc,
            "embed_seconds": round(secs, 1),
        }
        print(f"{lang}: {len(rows)} chunks, shape {vecs.shape}, max_tok {max(lens)}, "
              f"truncated {trunc}, {secs:.0f}s", flush=True)
    manifest["total_build_seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("done", manifest["total_build_seconds"], "s")


if __name__ == "__main__":
    main()
