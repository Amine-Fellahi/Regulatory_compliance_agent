"""answer(question, lang) -> AnswerResult. Pipeline: route, retrieve, gate, assemble, generate, verify."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import checks, gate, routing
from .cache import DiskCache, request_key, sha256_text
from .config import GenConfig
from .context import Context, build_context, render_user_message
from .disclaimer import UNVERIFIED, render_final
from .llm import GenerationError, LLMRequest, LLMResponse, ReplayClient
from .schema import ANSWER_SCHEMA, AnswerResult


@dataclass
class HitLike:
    """Same attributes as retrieval.search.Hit (so fixtures load without numpy)."""
    rank: int
    parent_id: str
    chunk_id: str
    framework: str
    lang: str = ""
    score: float = 0.0
    dense_cosine: float = 0.0
    is_amending: bool = False
    amends: list = field(default_factory=list)
    text: str = ""
    n_chunks_matched: int = 1


@dataclass
class SearchLike:
    query: str
    lang: str
    mode: str
    top1_dense_cosine: float | None
    hits: list


class FixtureRetriever:
    """Replays saved retrieval results (no model load). File: {"<lang>|<question>": {"primary":..., "empco_date":...}}."""

    def __init__(self, path):
        from pathlib import Path
        self.data = json.loads(Path(path).read_text(encoding="utf-8"))["entries"]

    def search(self, query, lang, *, mode="hybrid", top_k=5, frameworks=None, include_amending=True, collapse=True):
        key = f"{lang}|{query}"
        if key not in self.data:
            raise KeyError(f"no retrieval fixture for {key!r}; available: {sorted(self.data)}")
        rec = self.data[key]["empco_date" if frameworks == ["empco"] else "primary"]
        hits = [HitLike(**h) for h in rec["hits"]][:top_k]
        return SearchLike(query, lang, mode, rec["top1_dense_cosine"], hits)


def load_system_prompt(cfg: GenConfig) -> tuple[str, str]:
    text = cfg.system_prompt_path.read_text(encoding="utf-8")
    return text, sha256_text(text)


def build_request(cfg: GenConfig, question: str, lang: str, ctx: Context,
                  extra: dict | None = None) -> tuple[LLMRequest, str, str]:
    system, sys_hash = load_system_prompt(cfg)
    user = render_user_message(question, lang, ctx)
    messages = [{"role": "user", "content": user}]
    key = request_key(cfg.model, cfg.effort, cfg.max_tokens, sys_hash, messages, ANSWER_SCHEMA, extra)
    return LLMRequest(cfg.model, cfg.effort, cfg.max_tokens, system, messages, ANSWER_SCHEMA, key), sys_hash, user


def _hit_ids(hits) -> list:
    return [h.parent_id for h in hits]


def answer(question: str, lang: str, *, config: GenConfig | None = None, client=None, retriever=None,
           answer_checks: dict | None = None, gold_required: list | None = None,
           expected_behavior: str | None = None, retrieval_run_id: str | None = None) -> AnswerResult:
    cfg = config or GenConfig()
    if client is None or retriever is None:
        raise ValueError("client and retriever must be passed explicitly (no implicit live calls)")
    res = AnswerResult(question=question, lang=lang, retrieval_run_id=retrieval_run_id)
    trace = res.trace

    def step(name, t0, **info):
        trace.append({"step": name, "ms": round((time.perf_counter() - t0) * 1000, 1), **info})

    # 1 route
    t0 = time.perf_counter()
    dk, ec = routing.date_keywords_found(question, lang), routing.empco_cues_found(question, lang)
    date_intent = bool(dk) and bool(ec)
    step("route", t0, date_intent=date_intent, date_keywords=dk, empco_cues=ec)

    # 2 retrieve
    t0 = time.perf_counter()
    sr = retriever.search(question, lang, mode=cfg.mode, top_k=cfg.top_k, frameworks=None,
                          include_amending=cfg.include_amending)
    date_hits = []
    if date_intent:
        sr2 = retriever.search(question, lang, mode=cfg.mode, top_k=cfg.date_pass_top_k, frameworks=["empco"],
                               include_amending=True)
        date_hits = list(sr2.hits)
    res.retrieval = {"mode": cfg.mode, "include_amending": cfg.include_amending, "top_k": cfg.top_k,
                     "top1_dense_cosine": sr.top1_dense_cosine, "hits": _hit_ids(sr.hits),
                     "date_intent": date_intent, "date_pass_hits": _hit_ids(date_hits)}
    step("retrieve", t0, hits=_hit_ids(sr.hits), date_pass_hits=_hit_ids(date_hits),
         top1_dense_cosine=sr.top1_dense_cosine)

    # 3 gate
    t0 = time.perf_counter()
    g = gate.check(sr.top1_dense_cosine, lang, cfg)
    step("gate", t0, passed=g.passed, floor=g.floor, calibrated=cfg.gate_floor_calibrated, reason=g.reason)
    if not g.passed:
        res.status, res.abstained, res.abstained_by, res.abstain_reason = "refused_gate", True, "gate", "out_of_domain"
        res.final_text = render_final(lang, abstain_reason="out_of_domain", answer="", plain="", citations=[], warnings=[])
        return res

    # 4 assemble
    t0 = time.perf_counter()
    ctx = build_context(sr.hits, cfg, lang, date_hits)
    res.context_ids = [b.parent_id for b in ctx.blocks]
    res.context_chunk_ids = sorted(ctx.chunk_ids)
    res.context_dropped = ctx.dropped
    extra = None
    if cfg.use_cache and getattr(client, "cacheable", False) and hasattr(client, "cache_identity"):
        try:
            extra = client.cache_identity()   # e.g. Ollama model digest + options; may need the local server
        except GenerationError as e:
            res.status = "error"
            res.warnings.append(f"generation failed: {e}")
            step("assemble", t0, error=str(e))
            res.final_text = render_final(lang, abstain_reason=None, answer="", plain="", citations=[], warnings=res.warnings)
            return res
    req, sys_hash, user = build_request(cfg, question, lang, ctx, extra)
    res.prompt_hash, res.request_hash, res.model = sys_hash, req.key, cfg.model
    res.rendered_user_message = user
    step("assemble", t0, blocks=res.context_ids, est_tokens=ctx.est_tokens, dropped=ctx.dropped)

    # 5 generate
    t0 = time.perf_counter()
    cache = DiskCache(cfg.cache_dir)
    resp: LLMResponse | None = None
    if cfg.use_cache and getattr(client, "cacheable", False):
        rec = cache.get(req.key)
        if rec:
            resp, res.cache_hit = LLMResponse(**rec["response"]), True
    if resp is None:
        try:
            resp = client.generate(req)
        except GenerationError as e:
            res.status = "error"
            res.warnings.append(f"generation failed: {e}")
            step("generate", t0, error=str(e))
            res.final_text = render_final(lang, abstain_reason=None, answer="", plain="", citations=[], warnings=res.warnings)
            return res
        if cfg.use_cache and getattr(client, "cacheable", False):
            cache.put(req.key, {"response": resp.__dict__, "model": cfg.model})
    res.cache_hit = res.cache_hit or isinstance(client, ReplayClient)
    res.usage, res.request_id = resp.usage, resp.request_id
    res.model = resp.model or cfg.model          # response.model as served, logged per call
    res.local = bool(getattr(client, "zero_cost", False))
    res.cost_usd = 0.0 if (res.cache_hit or res.local) else cfg.cost_usd(resp.usage)
    step("generate", t0, cache_hit=res.cache_hit, served_model=resp.model, usage=resp.usage, stop_reason=resp.stop_reason,
         cost_usd=res.cost_usd, local=res.local, **({"meta": resp.meta} if resp.meta else {}))

    # 6 verify (no repair retry: failure => 'unverified' + warning)
    t0 = time.perf_counter()
    try:
        obj = json.loads(resp.text)
    except json.JSONDecodeError as e:
        res.status = "error"
        res.warnings.append(f"model output is not valid JSON: {e}")
        step("verify", t0, error="json")
        res.final_text = render_final(lang, abstain_reason=None, answer="", plain="", citations=[], warnings=res.warnings)
        return res
    results = checks.run_checks(obj, lang=lang, ctx=ctx, date_intent=date_intent,
                                empco_theme=bool(ec), answer_checks=answer_checks,
                                gold_required=gold_required, expected_behavior=expected_behavior)
    res.checks = {k: {"ok": v.ok, "detail": v.detail} for k, v in results.items()}
    ok = checks.hard_ok(results)
    if "schema" in results and not results["schema"].ok:
        res.status = "unverified"
        res.warnings.append(UNVERIFIED[lang])
        step("verify", t0, ok=False, failed=["schema"])
        res.final_text = render_final(lang, abstain_reason=None, answer="", plain="", citations=[], warnings=res.warnings)
        return res

    res.abstained = obj["abstain"]
    res.model_language = obj["language"]
    res.confidence, res.caveats = obj["confidence"], obj["caveats"]
    if obj["abstain"]:
        res.abstained_by = "llm"
        res.abstain_reason = obj["abstain_reason"] or "insufficient_context"
        res.status = "abstained"
        res.citations = obj["citations"]  # preserve raw citations so re-check is consistent
    else:
        res.answer, res.plain_explanation, res.citations = obj["answer"], obj["plain_explanation"], obj["citations"]
        res.status = "verified" if ok else "unverified"
    if not ok:
        res.status = "unverified"
        res.warnings.append(UNVERIFIED[lang])
    for k, v in results.items():
        if not v.ok and k not in checks.RUNTIME_HARD:
            res.warnings.append(f"check {k}: {v.detail}")
    failed = [k for k, v in results.items() if not v.ok]
    step("verify", t0, ok=ok, failed=failed)
    res.final_text = render_final(lang, abstain_reason=res.abstain_reason if res.abstained else None,
                                  answer=res.answer, plain=res.plain_explanation, citations=res.citations,
                                  warnings=res.warnings)
    return res
