"""Answer JSON schema (strict), a tiny stdlib validator, and the AnswerResult dataclass."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

ABSTAIN_REASONS = ["not_in_corpus", "insufficient_context", "out_of_domain"]

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["language", "abstain", "abstain_reason", "answer", "plain_explanation",
                 "citations", "confidence", "caveats"],
    "properties": {
        "language": {"type": "string", "enum": ["EN", "FR"]},
        "abstain": {"type": "boolean"},
        # when abstain is false, send the empty string
        "abstain_reason": {"type": "string", "enum": ABSTAIN_REASONS + [""]},
        "answer": {"type": "string"},
        "plain_explanation": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["id", "parent_id", "chunk_id", "quote"],
                "properties": {k: {"type": "string"} for k in ("id", "parent_id", "chunk_id", "quote")},
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
}


def validate(obj, schema=ANSWER_SCHEMA, path="$") -> list[str]:
    """Return a list of error strings (empty = valid). Supports the subset used above."""
    errs: list[str] = []
    t = schema.get("type")
    if t == "object":
        if not isinstance(obj, dict):
            return [f"{path}: expected object"]
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}.{k}: missing")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            errs += [f"{path}.{k}: unexpected property" for k in obj if k not in props]
        for k, sub in props.items():
            if k in obj:
                errs += validate(obj[k], sub, f"{path}.{k}")
    elif t == "array":
        if not isinstance(obj, list):
            return [f"{path}: expected array"]
        for i, x in enumerate(obj):
            errs += validate(x, schema["items"], f"{path}[{i}]")
    elif t == "string":
        if not isinstance(obj, str):
            return [f"{path}: expected string"]
    elif t == "boolean":
        if not isinstance(obj, bool):
            return [f"{path}: expected boolean"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in enum")
    return errs


@dataclass
class AnswerResult:
    question: str
    lang: str
    status: str = "pending"          # verified | unverified | abstained | refused_gate | error
    abstained: bool = False
    abstained_by: str | None = None  # 'gate' | 'llm' | None
    abstain_reason: str | None = None
    answer: str = ""
    plain_explanation: str = ""
    citations: list = field(default_factory=list)
    confidence: str | None = None
    caveats: list = field(default_factory=list)
    final_text: str = ""             # code-assembled: answer/abstain + warning + disclaimer
    warnings: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    # retrieval
    retrieval: dict = field(default_factory=dict)   # mode, top1_dense_cosine, hits, date_intent, date_pass_hits
    retrieval_run_id: str | None = None
    context_ids: list = field(default_factory=list)
    context_chunk_ids: list = field(default_factory=list)   # every chunk id shown to the model (membership check)
    model_language: str | None = None                       # the `language` field the model returned
    context_dropped: list = field(default_factory=list)
    # generation
    model: str | None = None
    prompt_hash: str | None = None
    request_hash: str | None = None
    usage: dict | None = None
    cost_usd: float = 0.0
    local: bool = False              # zero-cost client (mock or local model): cost booked as 0.0
    request_id: str | None = None
    cache_hit: bool = False
    trace: list = field(default_factory=list)
    rendered_user_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
