"""Retrieval over the built index: dense or hybrid (BM25 + dense, RRF k=60).

Sub-chunks are collapsed to parent_article_id by max score. The raw top-1 dense cosine
(over the filtered candidate set, before collapse/fusion) is returned for refusal thresholds.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embedders import Embedder
from .store import load_lang

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "index"
RRF_K = 60
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase + accent folding, no stemming."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return _TOK.findall(t)


@dataclass
class Hit:
    rank: int
    parent_id: str
    chunk_id: str          # best-scoring chunk within the parent
    framework: str
    lang: str
    score: float           # score used for ranking (dense cosine, or RRF)
    dense_cosine: float    # dense cosine of the best chunk (always populated)
    is_amending: bool
    amends: list
    text: str
    n_chunks_matched: int = 1


@dataclass
class SearchResult:
    query: str
    lang: str
    mode: str
    top1_dense_cosine: float | None   # raw, over filtered candidates; refusal signal
    hits: list[Hit] = field(default_factory=list)


class Retriever:
    def __init__(self, embedder: Embedder, index_dir: Path | None = None):
        self.embedder = embedder
        self.dir = Path(index_dir) if index_dir else INDEX / embedder.slug
        self.emb, self.meta, self.bm25 = {}, {}, {}
        for lang in ("EN", "FR"):
            e, m = load_lang(self.dir, lang)
            self.emb[lang], self.meta[lang] = e, m
            self.bm25[lang] = BM25Okapi([tokenize(self._embed_text(x)) for x in m])

    @staticmethod
    def _embed_text(m: dict) -> str:
        # embed_text is not stored in meta; BM25 uses title + text (+ label) for lexical match
        return " ".join(filter(None, [m.get("framework"), m.get("part"), m.get("number"),
                                      m.get("title"), m["text"]]))

    def search(self, query: str, lang: str, *, mode: str = "hybrid", top_k: int = 5,
               frameworks: list[str] | None = None, include_amending: bool = True,
               collapse: bool = True) -> SearchResult:
        if lang not in self.emb:
            raise ValueError(f"lang must be EN or FR, got {lang!r}")
        if mode not in ("dense", "hybrid"):
            raise ValueError("mode must be 'dense' or 'hybrid'")
        meta = self.meta[lang]
        mask = np.array([(frameworks is None or m["framework"] in frameworks)
                         and (include_amending or not m["is_amending"]) for m in meta])
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return SearchResult(query, lang, mode, None, [])

        q = self.embedder.encode([query], is_query=True)[0]
        dense = self.emb[lang][idx] @ q                      # cosine (unit vectors)
        top1 = float(dense.max())
        d_order = np.argsort(-dense, kind="stable")

        if mode == "dense":
            score = dense.copy()
        else:
            bm = np.asarray(self.bm25[lang].get_scores(tokenize(query)))[idx]
            b_order = np.argsort(-bm, kind="stable")
            score = np.zeros(idx.size)
            for order, s in ((d_order, None), (b_order, bm)):
                for r, i in enumerate(order):
                    if s is not None and s[i] <= 0:      # no lexical match: no vote
                        continue
                    score[i] += 1.0 / (RRF_K + r + 1)

        order = np.argsort(-score, kind="stable")
        groups: dict[str, list[int]] = {}
        for i in order:
            m = meta[idx[i]]
            key = m["parent_article_id"] if collapse else m["chunk_id"]
            groups.setdefault(key, []).append(i)   # first = best (order is by score)
        hits = []
        for key, members in list(groups.items())[:top_k]:
            i = members[0]
            m = meta[idx[i]]
            hits.append(Hit(rank=len(hits) + 1, parent_id=m["parent_article_id"],
                            chunk_id=m["chunk_id"], framework=m["framework"], lang=lang,
                            score=float(score[i]), dense_cosine=float(dense[i]),
                            is_amending=bool(m["is_amending"]), amends=m.get("amends") or [],
                            text=m["text"], n_chunks_matched=len(members)))
        return SearchResult(query, lang, mode, top1, hits)
