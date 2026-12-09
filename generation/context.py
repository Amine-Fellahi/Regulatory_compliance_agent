"""Context assembly: retrieval hits -> parent texts from data/chunks -> labelled blocks within a token budget."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .config import GenConfig

FRAMEWORKS = ("ppwr", "ucpd", "empco")


@lru_cache(maxsize=None)
def _load(chunks_dir: str, lang: str) -> dict:
    parents: dict[str, list[dict]] = {}
    for fw in FRAMEWORKS:
        p = Path(chunks_dir) / fw / f"{lang}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                parents.setdefault(r["parent_article_id"], []).append(r)
    for rows in parents.values():
        rows.sort(key=lambda r: r["chunk_index"])
    return parents


def load_parents(lang: str, chunks_dir: Path) -> dict[str, list[dict]]:
    return _load(str(chunks_dir), lang)


@dataclass
class Block:
    priority: float
    rank: int
    kind: str
    framework: str
    amending: bool
    parent_id: str
    chunk_id: str                 # best-matching chunk
    chunk_ids: list               # all chunk ids whose text is included
    title: str
    text: str
    points: str | None = None     # point range for partial annexes
    pass_label: str | None = None
    partial: bool = False
    chunk_texts: dict = field(default_factory=dict)   # chunk_id -> that chunk's own text (quote check)

    def label(self, n: int) -> str:
        parts = [f"kind={self.kind}", f"framework={self.framework}",
                 f"amending={'yes' if self.amending else 'no'}", f"parent_id={self.parent_id}",
                 f"chunk_id={self.chunk_id}"]
        if len(self.chunk_ids) > 1:
            parts.append("chunk_ids=" + ",".join(self.chunk_ids))
        parts.append(f"title={self.title or '-'}")
        if self.points:
            parts.append(f"points={self.points}")
        if self.pass_label:
            parts.append(f"pass={self.pass_label}")
        return f"<<<BLOCK {n} | " + " | ".join(parts) + ">>>"

    def render(self, n: int) -> str:
        return f"{self.label(n)}\n{self.text}\n<<<END BLOCK {n}>>>"


@dataclass
class Context:
    blocks: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    est_tokens: int = 0

    @property
    def parent_ids(self) -> list:
        return [b.parent_id for b in self.blocks]

    @property
    def chunk_ids(self) -> set:
        return {c for b in self.blocks for c in b.chunk_ids}

    def texts(self) -> dict:
        return {b.parent_id: b.text for b in self.blocks}

    def chunk_texts(self) -> dict:
        """chunk_id -> text of that chunk, for every chunk shown to the model."""
        return {cid: t for b in self.blocks for cid, t in b.chunk_texts.items()}

    def render(self) -> str:
        return "\n\n".join(b.render(i + 1) for i, b in enumerate(self.blocks))


def _block_for_hit(hit, priority: float, parents: dict, pass_label: str | None) -> Block:
    rows = parents.get(hit.parent_id)
    if not rows:  # fallback: only the matched chunk text we were given
        return Block(priority, hit.rank, "unknown", hit.framework, bool(hit.is_amending), hit.parent_id,
                     hit.chunk_id, [hit.chunk_id], "", hit.text, pass_label=pass_label,
                     chunk_texts={hit.chunk_id: hit.text})
    first = rows[0]
    kind = first["part"]
    base = dict(priority=priority, rank=hit.rank, kind=kind, framework=first["framework"],
                amending=bool(first["is_amending"]), parent_id=hit.parent_id, chunk_id=hit.chunk_id,
                title=first.get("title") or "", pass_label=pass_label)
    ids = [r["chunk_id"] for r in rows]
    if kind == "annex" and len(rows) > 1 and getattr(hit, "n_chunks_matched", 1) < 2:
        i = ids.index(hit.chunk_id) if hit.chunk_id in ids else 0
        j = i + 1 if i + 1 < len(rows) else i - 1          # neighbouring chunk (next, else previous)
        sel = sorted({i, j})
        sub = [rows[k] for k in sel]
        return Block(**base, chunk_ids=[r["chunk_id"] for r in sub],
                     text="\n".join(r["text"] for r in sub),
                     points=" + ".join(str(r.get("sub_path")) for r in sub), partial=True,
                     chunk_texts={r["chunk_id"]: r["text"] for r in sub})
    return Block(**base, chunk_ids=ids, text="\n".join(r["text"] for r in rows),
                 points="all" if kind == "annex" else None,
                 chunk_texts={r["chunk_id"]: r["text"] for r in rows})


def build_context(primary_hits, cfg: GenConfig, lang: str, date_hits=()) -> Context:
    parents = load_parents(lang, cfg.chunks_dir)
    blocks: list[Block] = []
    seen: set[str] = set()
    for h in primary_hits:
        if h.parent_id not in seen:
            seen.add(h.parent_id)
            blocks.append(_block_for_hit(h, float(h.rank), parents, None))
    # date-pass hits sit just after top-1 in priority, so they are dropped after ranks >= 2
    for k, h in enumerate(date_hits):
        if h.parent_id not in seen:
            seen.add(h.parent_id)
            blocks.append(_block_for_hit(h, 1.0 + 0.1 * (k + 1), parents, cfg.date_pass_label))
    # presentation order: priority
    blocks.sort(key=lambda b: b.priority)
    ctx = Context(blocks=blocks)

    def tokens() -> int:
        return len(ctx.render()) // cfg.chars_per_token

    ctx.est_tokens = tokens()
    while ctx.est_tokens > cfg.context_token_budget and len(ctx.blocks) > 1:
        victim = max(ctx.blocks, key=lambda b: b.priority)
        ctx.blocks.remove(victim)
        ctx.dropped.append({"parent_id": victim.parent_id, "priority": victim.priority,
                            "reason": f"over budget ({ctx.est_tokens}>{cfg.context_token_budget} est tokens)"})
        ctx.est_tokens = tokens()
    return ctx


def render_user_message(question: str, lang: str, ctx: Context) -> str:
    return (f"Language: {lang}\n\nQuestion: {question}\n\n"
            f"Context blocks (use only these):\n\n{ctx.render()}\n")
