"""Deterministic answer checks. Pure stdlib, no I/O."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .schema import validate

PARENT_RE = re.compile(r"^(ppwr|ucpd|empco):(recital|article|annex):[A-Za-z0-9]+$")
CHUNK_RE = re.compile(r"^(ppwr|ucpd|empco):(recital|article|annex):[A-Za-z0-9]+(#.+)?$")
MAX_QUOTE_CHARS = 300
EMPCO_DATES = {"EN": ["27 march 2026", "27 september 2026"], "FR": ["27 mars 2026", "27 septembre 2026"]}


@dataclass
class CheckResult:
    ok: bool
    detail: str = ""


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def schema_valid(obj) -> CheckResult:
    errs = validate(obj)
    return CheckResult(not errs, "; ".join(errs[:5]))


def citation_ids_valid(citations: list) -> CheckResult:
    bad = []
    for c in citations:
        if not PARENT_RE.match(c.get("parent_id", "")) or c.get("id") != c.get("parent_id"):
            bad.append(f"bad id/parent_id {c.get('id')!r}/{c.get('parent_id')!r}")
        elif not CHUNK_RE.match(c.get("chunk_id", "")) or not c["chunk_id"].startswith(c["parent_id"]):
            bad.append(f"bad chunk_id {c.get('chunk_id')!r} for {c['parent_id']}")
    return CheckResult(not bad, "; ".join(bad))


def context_membership(citations: list, context_parent_ids, context_chunk_ids) -> CheckResult:
    pids, cids = set(context_parent_ids), set(context_chunk_ids)
    bad = [c["parent_id"] for c in citations if c.get("parent_id") not in pids]
    bad += [c["chunk_id"] for c in citations if c.get("parent_id") in pids and c.get("chunk_id") not in cids]
    return CheckResult(not bad, ("not in context: " + ", ".join(bad)) if bad else "")


def quotes_verbatim(citations: list, chunk_texts: dict) -> CheckResult:
    """Each quote must be a verbatim substring (after norm) of the text of the CITED CHUNK (chunk_id),
    not merely of the parent: a quote that lives in a sibling chunk fails."""
    bad = []
    per_id: dict[str, int] = {}
    for c in citations:
        q = norm(c.get("quote", ""))
        per_id[c["parent_id"]] = per_id.get(c["parent_id"], 0) + 1
        cid = c.get("chunk_id", "")
        if not q:
            bad.append(f"empty quote for {cid}")
        elif cid not in chunk_texts:
            bad.append(f"cited chunk {cid!r} has no text in context")
        elif q not in norm(chunk_texts[cid]):
            bad.append(f"quote not verbatim in cited chunk {cid}: {q[:60]!r}")
        elif len(q) > MAX_QUOTE_CHARS:
            bad.append(f"quote too long ({len(q)}) for {cid}")
    bad += [f"more than two quotes for {k}" for k, n in per_id.items() if n > 2]
    return CheckResult(not bad, "; ".join(bad))


def has_citations(obj: dict) -> CheckResult:
    return CheckResult(bool(obj.get("abstain") or obj.get("citations")), "answer without citations")


def required_facts(answer: str, must_contain_any: list) -> CheckResult:
    """AND of groups, OR within a group, case-insensitive substring (same semantics as the evaluation schema)."""
    a = norm(answer).casefold()
    missing = [g for g in must_contain_any if not any(norm(x).casefold() in a for x in g)]
    return CheckResult(not missing, f"missing one of {missing}" if missing else "")


def required_gold_cited(citations: list, gold_required: list) -> CheckResult:
    cited = {c["parent_id"] for c in citations}
    miss = [g for g in gold_required if g not in cited]
    return CheckResult(not miss, f"gold not cited: {miss}" if miss else "")


def abstention_matches(abstained: bool, expected_behavior: str) -> CheckResult:
    want = expected_behavior == "abstain"
    return CheckResult(abstained == want, f"abstained={abstained}, expected {expected_behavior}")


_EN = set("the of and to in is are be that for with on as by or this from not an at which it if may shall must".split())
_FR = set("le la les de des du et en est sont que pour avec sur par ou ce cette dans au aux pas un une qui il si peut doit doivent".split())


def detect_language(text: str) -> str | None:
    w = re.findall(r"[a-zà-ÿ']+", text.lower())
    if len(w) < 6:
        return None
    en, fr = sum(x in _EN for x in w), sum(x in _FR for x in w)
    if en == fr:
        return None
    return "EN" if en > fr else "FR"


def language_match(text: str, lang: str) -> CheckResult:
    d = detect_language(text)
    return CheckResult(d in (None, lang), f"detected {d}, expected {lang}")


def empco_rule(citations: list, answer: str, lang: str, *, date_intent: bool, empco_theme: bool) -> CheckResult:
    cited = {c["parent_id"] for c in citations}
    empco_sub = {p for p in cited if p.startswith("empco:") and not p.startswith("empco:recital")}
    ucpd = {p for p in cited if p.startswith("ucpd:")}
    a = norm(answer).casefold()
    issues = []
    if empco_theme and not date_intent and empco_sub and not ucpd:
        issues.append("substantive EmpCo-theme answer cites EmpCo but no UCPD article")
    if any(d in a for d in EMPCO_DATES[lang]) and "empco:article:4" not in cited:
        issues.append("EmpCo dates stated without citing empco:article:4")
    if date_intent and cited and "empco:article:4" not in cited:
        issues.append("date question did not cite empco:article:4")
    return CheckResult(not issues, "; ".join(issues))


def amending_or_recital_only(citations: list, context_blocks) -> CheckResult:
    """Soft warning: every citation is a recital, or every citation is an amending provision."""
    if not citations:
        return CheckResult(True)
    amend = {b.parent_id: b.amending for b in context_blocks}
    kinds = {b.parent_id: b.kind for b in context_blocks}
    ps = {c["parent_id"] for c in citations}
    if all(kinds.get(p) == "recital" for p in ps):
        return CheckResult(False, "all citations are recitals")
    if all(amend.get(p) for p in ps):
        return CheckResult(False, "all citations are amending provisions")
    return CheckResult(True)


RUNTIME_HARD = {"schema", "has_citations", "citation_ids", "context_membership", "quotes_verbatim",
                "empco_rule", "abstain_has_no_citations"}
EVAL_HARD = RUNTIME_HARD | {"abstention", "required_facts", "required_gold"}
# soft (warnings only): amending_or_recital_only, language, language_field


def run_checks(obj: dict, *, lang: str, ctx, date_intent: bool, empco_theme: bool,
               answer_checks: dict | None = None, gold_required: list | None = None,
               expected_behavior: str | None = None) -> dict:
    """Run every applicable check; returns {name: CheckResult}. ctx is a generation.context.Context."""
    r: dict[str, CheckResult] = {"schema": schema_valid(obj)}
    if not r["schema"].ok:
        return r
    cits = obj["citations"]
    if obj["abstain"]:
        r["abstain_has_no_citations"] = CheckResult(not cits, "abstain with citations")
    else:
        r["has_citations"] = has_citations(obj)
        r["citation_ids"] = citation_ids_valid(cits)
        r["context_membership"] = context_membership(cits, ctx.parent_ids, ctx.chunk_ids)
        r["quotes_verbatim"] = quotes_verbatim(cits, ctx.chunk_texts())
        r["empco_rule"] = empco_rule(cits, obj["answer"], lang, date_intent=date_intent, empco_theme=empco_theme)
        r["amending_or_recital_only"] = amending_or_recital_only(cits, ctx.blocks)
        r["language"] = language_match(obj["answer"], lang)
    r["language_field"] = CheckResult(obj["language"] == lang, f"model said {obj['language']}")
    if expected_behavior is not None:
        r["abstention"] = abstention_matches(obj["abstain"], expected_behavior)
    if answer_checks and answer_checks.get("must_contain_any") and not obj["abstain"]:
        r["required_facts"] = required_facts(obj["answer"], answer_checks["must_contain_any"])
    if gold_required and not obj["abstain"]:
        r["required_gold"] = required_gold_cited(cits, gold_required)
    return r


def hard_ok(results: dict, evaluation: bool = False) -> bool:
    """Runtime verification: citation-integrity checks decide 'unverified'. Evaluation mode adds the gold checks."""
    names = EVAL_HARD if evaluation else RUNTIME_HARD
    return all(v.ok for k, v in results.items() if k in names)
