"""Retrieval smoke tests. Require a built index (python -m retrieval.build_index).
Known-item queries are hardcoded here on purpose (gold set lives in evaluation/ later)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from retrieval.build_index import CHUNKS, INDEX, ROOT, load_chunks
from retrieval.embedders import BGEM3Embedder
from retrieval.search import Retriever
from retrieval.store import load_lang

IDX = INDEX / "bge-m3"
MANIFEST = json.loads((IDX / "manifest.json").read_text()) if (IDX / "manifest.json").exists() else None
pytestmark = pytest.mark.skipif(MANIFEST is None, reason="index not built")


@pytest.fixture(scope="module")
def R():
    emb = BGEM3Embedder(device="cpu", revision=MANIFEST["embedder"]["revision"])
    return Retriever(emb)


def test_integrity():
    for lang in ("EN", "FR"):
        e, m = load_lang(IDX, lang)
        rows, files = load_chunks(lang)
        assert e.shape == (492, 1024) and e.dtype == np.float32
        assert len(m) == len(rows) == 492
        assert np.isfinite(e).all()
        assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-4)
        assert [x["chunk_id"] for x in m] == [r["chunk_id"] for r in rows]
        assert all(x["lang"] == lang for x in m)
        mf = MANIFEST["langs"][lang]
        assert mf["truncated_count"] == 0
        assert mf["chunk_files_sha256"] == files          # index not stale
        assert hashlib.sha256((IDX / lang / "embeddings.npy").read_bytes()).hexdigest() == mf["embeddings_sha256"]


def test_self_retrieval(R):
    # querying with a chunk's own text must return it (or its parent) at rank 1
    for lang in ("EN", "FR"):
        m = R.meta[lang]
        for i in range(0, len(m), 25):
            res = R.search(m[i]["text"][:1500], lang, mode="dense", top_k=1)
            assert res.hits[0].parent_id == m[i]["parent_article_id"], (lang, m[i]["chunk_id"])


KNOWN = [  # (query, lang, expected parent id in top-3)
    ("misleading actions", "EN", "ucpd:article:6"),
    ("actions trompeuses", "FR", "ucpd:article:6"),
    ("misleading omissions", "EN", "ucpd:article:7"),
    ("aggressive commercial practices", "EN", "ucpd:article:8"),
    ("pratiques commerciales agressives", "FR", "ucpd:article:8"),
]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
@pytest.mark.parametrize("q,lang,exp", KNOWN)
def test_known_item(R, q, lang, exp, mode):
    res = R.search(q, lang, mode=mode, top_k=3, frameworks=["ucpd"])
    assert exp in [h.parent_id for h in res.hits], [h.parent_id for h in res.hits]


def test_filters_and_lang(R):
    r = R.search("packaging", "EN", frameworks=["empco"], top_k=10)
    assert r.hits and all(h.framework == "empco" and h.lang == "EN" for h in r.hits)
    r = R.search("emballage", "FR", top_k=10)
    assert all(h.lang == "FR" for h in r.hits)
    r = R.search("environmental claims", "EN", frameworks=["empco"], include_amending=False, top_k=20)
    assert all(not h.is_amending for h in r.hits)
    r = R.search("environmental claims", "EN", frameworks=["empco"], include_amending=True, top_k=20)
    assert any(h.is_amending for h in r.hits)
    with pytest.raises(ValueError):
        R.search("x", "DE")


def test_collapse(R):
    r = R.search("ppwr annex table", "EN", frameworks=["ppwr"], top_k=50, mode="dense")
    pids = [h.parent_id for h in r.hits]
    assert len(pids) == len(set(pids))
    r2 = R.search("ppwr annex table", "EN", frameworks=["ppwr"], top_k=50, mode="dense", collapse=False)
    assert len({h.chunk_id for h in r2.hits}) == len(r2.hits)


def test_determinism(R):
    a = R.search("misleading actions", "EN", mode="hybrid", top_k=5)
    b = R.search("misleading actions", "EN", mode="hybrid", top_k=5)
    assert [(h.chunk_id, h.score) for h in a.hits] == [(h.chunk_id, h.score) for h in b.hits]
    assert a.top1_dense_cosine == b.top1_dense_cosine


def test_out_of_scope_scores_lower(R):
    inscope = R.search("misleading actions", "EN", mode="dense").top1_dense_cosine
    for q in ["recipe for chocolate cake", "who won the 1998 football world cup"]:
        assert R.search(q, "EN", mode="dense").top1_dense_cosine < inscope
