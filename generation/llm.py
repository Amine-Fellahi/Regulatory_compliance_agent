"""LLM clients. Nothing imports the anthropic package at module import time. AnthropicClient is never executed in stage 1."""
from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from .cache import DiskCache


@dataclass
class LLMRequest:
    model: str
    effort: str
    max_tokens: int
    system: str
    messages: list
    schema: dict
    key: str = ""                  # request hash (cache key)


@dataclass
class LLMResponse:
    text: str                      # JSON string conforming to the schema
    model: str | None = None       # response.model as served
    usage: dict | None = None
    request_id: str | None = None
    stop_reason: str | None = None
    meta: dict | None = None       # backend extras (Ollama: digest, num_ctx, ...); optional, absent in old cache files


class GenerationError(RuntimeError):
    pass


class CacheMiss(GenerationError):
    pass


class LLMClient(Protocol):
    cacheable: bool
    zero_cost: bool                # True => no money is spent (mock, local model); cost is booked as 0.0

    def generate(self, req: LLMRequest) -> LLMResponse: ...


_BLOCK = re.compile(r"<<<BLOCK (\d+) \| (.*?)>>>\n(.*?)\n<<<END BLOCK \1>>>", re.S)


def parse_blocks(user_message: str) -> list[dict]:
    out = []
    for n, label, text in _BLOCK.findall(user_message):
        attrs = dict(p.split("=", 1) for p in label.split(" | ") if "=" in p)
        out.append({"n": int(n), **attrs, "text": text})
    return out


def _short_quote(text: str, limit: int = 160) -> str:
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    if len(line) <= limit:
        return line
    cut = line[:limit]
    return cut[: cut.rfind(" ")] if " " in cut else cut


class MockClient:
    """Deterministic canned JSON: cites the first block (top-1 retrieved parent). The quote is the first line of the
    block text, which belongs to the block's FIRST chunk, so the citation names that chunk (verbatim in the cited chunk)."""
    cacheable = False
    zero_cost = True

    def generate(self, req: LLMRequest) -> LLMResponse:
        user = req.messages[-1]["content"]
        lang = "FR" if user.startswith("Language: FR") else "EN"
        blocks = parse_blocks(user)
        if not blocks:
            obj = {"language": lang, "abstain": True, "abstain_reason": "insufficient_context", "answer": "",
                   "plain_explanation": "", "citations": [], "confidence": "low", "caveats": []}
        else:
            b = blocks[0]
            first_chunk = (b.get("chunk_ids") or b.get("chunk_id", "")).split(",")[0]
            obj = {"language": lang, "abstain": False, "abstain_reason": "",
                   "answer": ("[MOCK] Reponse factice fondee sur " if lang == "FR" else "[MOCK] Canned answer based on ")
                             + b["parent_id"] + ".",
                   "plain_explanation": "[MOCK]",
                   "citations": [{"id": b["parent_id"], "parent_id": b["parent_id"],
                                  "chunk_id": first_chunk, "quote": _short_quote(b["text"])}],
                   "confidence": "low", "caveats": ["mock client, no model was called"]}
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        return LLMResponse(text=text, model="mock", usage=usage, request_id="mock", stop_reason="end_turn")


class ReplayClient:
    """Serves responses from the on-disk cache only; a miss raises."""
    cacheable = False
    zero_cost = True               # replay spends nothing

    def __init__(self, cache: DiskCache):
        self.cache = cache

    def generate(self, req: LLMRequest) -> LLMResponse:
        rec = self.cache.get(req.key)
        if rec is None:
            raise CacheMiss(f"no cached response for request {req.key[:12]}")
        return LLMResponse(**rec["response"])


@dataclass
class BudgetGuard:
    """Hard spend cap. cap_usd has no default: a live run must supply one."""
    cap_usd: float
    spent_usd: float = 0.0

    def __post_init__(self):
        if self.cap_usd is None or self.cap_usd <= 0:
            raise ValueError("a positive --budget-usd is required for live runs")

    def check(self, worst_case_usd: float) -> None:
        if self.spent_usd + worst_case_usd > self.cap_usd:
            raise GenerationError(f"budget cap ${self.cap_usd:.4f} would be exceeded "
                                  f"(spent ${self.spent_usd:.4f} + worst case ${worst_case_usd:.4f})")

    def add(self, usd: float) -> None:
        self.spent_usd += usd


class AnthropicClient:
    """Live client. NOT EXECUTED in stage 1. Lazy import; credentials come only from the environment (SDK default)."""
    cacheable = True
    zero_cost = False

    def __init__(self, budget: BudgetGuard | None, cfg):
        if budget is None:
            raise ValueError("AnthropicClient requires a BudgetGuard (explicit --budget-usd)")
        self.budget, self.cfg = budget, cfg
        self._client = None

    def _sdk(self):
        if self._client is None:
            import anthropic  # lazy: only when a live call is actually made
            self._client = anthropic.Anthropic()
        return self._client

    def generate(self, req: LLMRequest) -> LLMResponse:
        pin, pout, _ = self.cfg.prices()
        chars = len(req.system) + sum(len(m["content"]) for m in req.messages)
        self.budget.check((chars / self.cfg.chars_per_token * pin + req.max_tokens * pout) / 1e6)
        # Request shape per Anthropic docs (claude-api skill): thinking omitted (adaptive default on Sonnet 5.5),
        # effort + json_schema inside output_config, no temperature/top_p, no prefill, no forced tool_choice,
        # no server-side fallbacks.
        resp = self._sdk().messages.create(
            model=req.model, max_tokens=req.max_tokens, system=req.system, messages=req.messages,
            output_config={"effort": req.effort, "format": {"type": "json_schema", "schema": req.schema}},
        )
        if resp.stop_reason in ("refusal", "max_tokens"):
            raise GenerationError(f"stop_reason={resp.stop_reason}")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        self.budget.add(self.cfg.cost_usd(usage))
        return LLMResponse(text=text, model=resp.model, usage=usage,
                           request_id=getattr(resp, "_request_id", None), stop_reason=resp.stop_reason)


# ----------------------------------------------------------------------------------------------------------------
# Local Ollama client. It NEVER starts, pulls or lists models through the `ollama` binary: it only talks HTTP to an
# already running server on this machine. Built and tested against a FAKE local server only (no real model run yet).
# ----------------------------------------------------------------------------------------------------------------
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
JSON_INSTRUCTION = ("Respond with a single JSON object that matches the provided JSON schema exactly, "
                    "with no text before or after it.")


class OllamaUnavailable(GenerationError):
    pass


def normalize_host(raw: str | None) -> str:
    raw = (raw or "").strip() or DEFAULT_OLLAMA_HOST
    if "://" not in raw:
        raw = "http://" + raw
    u = urlparse(raw)
    host = u.hostname or ""
    port = u.port or 11434
    return f"{u.scheme}://{'[' + host + ']' if ':' in host else host}:{port}"


def is_loopback_host(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _http_json(method: str, url: str, body: dict | None, connect_timeout: float, read_timeout: float):
    """Return (status, parsed_json). requests is used when importable; otherwise stdlib urllib (same behaviour).
    Raises OllamaUnavailable on connection failure, GenerationError on timeout (never retried here)."""
    try:
        import requests  # lazy; not imported at module load
    except ImportError:
        requests = None
    if requests is not None:
        try:
            r = requests.request(method, url, json=body, timeout=(connect_timeout, read_timeout))
        except requests.exceptions.Timeout as e:
            raise GenerationError(f"Ollama request timed out ({e.__class__.__name__})") from e
        except requests.exceptions.ConnectionError as e:
            raise OllamaUnavailable(str(e)) from e
        status, raw = r.status_code, r.content
    else:
        import socket
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode("utf-8") if body is not None else None
        rq = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(rq, timeout=read_timeout) as r:
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read()
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise GenerationError("Ollama request timed out") from e
            raise OllamaUnavailable(str(e.reason)) from e
        except (socket.timeout, TimeoutError) as e:
            raise GenerationError("Ollama request timed out") from e
    try:
        return status, json.loads(raw.decode("utf-8")) if raw else {}
    except ValueError:
        return status, {"_raw": raw[:300].decode("utf-8", "replace")}


class OllamaClient:
    """Local model through a running Ollama server (loopback only unless allow_remote=True). Cost is zero."""
    cacheable = True
    zero_cost = True

    def __init__(self, model: str, *, host: str | None = None, num_ctx: int = 4096, num_predict: int = 700,
                 keep_alive: str = "30s", temperature: float = 0.0, seed: int = 0, allow_remote: bool = False,
                 connect_timeout: float = 3.0, read_timeout: float = 300.0):
        if not model:
            raise ValueError("an Ollama model name is required")
        self.base = normalize_host(host if host is not None else os.environ.get("OLLAMA_HOST"))
        if not allow_remote and not is_loopback_host(self.base):
            raise ValueError(f"refusing non-loopback Ollama host {self.base!r} (pass allow_remote=True to override)")
        self.model, self.num_ctx, self.num_predict = model, num_ctx, num_predict
        self.keep_alive, self.temperature, self.seed = keep_alive, temperature, seed
        self.connect_timeout, self.read_timeout = connect_timeout, read_timeout
        self.digest: str | None = None
        self.served_model: str | None = None

    # -- transport with the retry policy: one retry on connection error only, never on timeout
    def _call(self, method: str, path: str, body: dict | None = None):
        url = self.base + path
        last = None
        for _ in range(2):
            try:
                return _http_json(method, url, body, self.connect_timeout, self.read_timeout)
            except OllamaUnavailable as e:
                last = e
        raise OllamaUnavailable(f"cannot reach Ollama at {self.base} ({last}). Start `ollama serve` yourself; "
                                f"this program never launches it.") from last

    def resolve_digest(self) -> str:
        """Model digest from GET /api/tags (a server call, not the `ollama` binary)."""
        if self.digest:
            return self.digest
        status, data = self._call("GET", "/api/tags")
        if status != 200:
            raise GenerationError(f"Ollama /api/tags returned HTTP {status}")
        names = {self.model, self.model if ":" in self.model else self.model + ":latest"}
        for m in data.get("models", []):
            if m.get("name") in names or m.get("model") in names:
                self.digest, self.served_model = m.get("digest") or "unknown", m.get("name") or self.model
                return self.digest
        raise GenerationError(f"model {self.model!r} is not available on the local Ollama server; "
                              f"this client never pulls models")

    def cache_identity(self) -> dict:
        """Everything besides the prompt that changes the output; folded into the cache key."""
        return {"backend": "ollama", "model": self.model, "digest": self.resolve_digest(), "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "temperature": self.temperature, "seed": self.seed}

    def build_body(self, req: LLMRequest) -> dict:
        system = (req.system.rstrip() + "\n\n" + JSON_INSTRUCTION) if req.system else JSON_INSTRUCTION
        return {"model": self.model, "stream": False, "format": req.schema, "keep_alive": self.keep_alive,
                "messages": [{"role": "system", "content": system}] + [dict(m) for m in req.messages],
                "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                            "num_predict": min(self.num_predict, req.max_tokens)}}

    def generate(self, req: LLMRequest) -> LLMResponse:
        digest = self.resolve_digest()
        status, data = self._call("POST", "/api/chat", self.build_body(req))
        if status != 200:
            raise GenerationError(f"Ollama /api/chat returned HTTP {status}: {str(data.get('error') or data)[:200]}")
        if data.get("done_reason") == "length":
            raise GenerationError("done_reason=length: output hit num_predict/num_ctx, the JSON is truncated")
        text = (data.get("message") or {}).get("content", "")
        usage = {"input_tokens": data.get("prompt_eval_count", 0) or 0, "output_tokens": data.get("eval_count", 0) or 0,
                 "cache_read_input_tokens": 0}
        return LLMResponse(text=text, model=data.get("model") or self.served_model or self.model, usage=usage,
                           request_id=None, stop_reason=data.get("done_reason"),
                           meta={"digest": digest, "num_ctx": self.num_ctx, "local": True})
