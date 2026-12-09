#!/usr/bin/env python3
"""Apply the deterministic answer checks to an answers run file (stdlib only, no model, no network).

    python3 evaluation/scripts/check_answers.py RUN.jsonl [--questions PATH] [--allow-hash-mismatch]
                                                [--json OUT.json] [-v]

RUN.jsonl is evaluation/runs/answers_<UTC>_<client>.jsonl (header line + one record per question; see
run_answers.py). The questions file defaults to the path in the header and its sha256 must equal the header's
question-file hash, otherwise the run is refused (override: --allow-hash-mismatch, flagged in the output).

Severity (fail = counted as an answer failure, warn = listed, metric = reported only):
  fail    schema, has_citations, citation_ids, context_membership, quotes_verbatim, abstain_has_no_citations,
          empco_rule, abstention, required_facts, required_gold, disclaimer
  warn    amending_or_recital_only, language (heuristic), language_field
  metric  runtime_verified (the generation layer's own verdict: status == 'verified')

Definitions (all quotes/ids are checked against data/chunks of the question's own language):
  citation_ids        id == parent_id, both exist as parent_article_id, chunk_id exists under that parent
  context_membership  cited parent in the context blocks AND cited chunk among the chunks shown to the model
  quotes_verbatim     quote is a substring (NFKC, whitespace, quote-mark normalised) of the CITED chunk's text,
                      <= 300 chars, <= 2 quotes per parent
  required_facts      answer_checks.must_contain_any: groups ANDed, alternatives ORed, case-insensitive
  required_gold       every gold.required parent id is cited
  abstention          abstained == (expected_behavior == 'abstain'); answerable=false must abstain
  empco_rule          category empco_via_ucpd: cites a ucpd:* id, never EmpCo-only; category empco_direct: cites
                      empco:article:4; any answer stating the EmpCo dates must cite empco:article:4
  disclaimer          final_text contains the code-owned disclaimer for the question language
Checks that do not apply to a record (for example quotes of an abstained answer) are absent, not passed.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from generation import checks as C  # noqa: E402  (stdlib-only module)
from generation.disclaimer import DISCLAIMER  # noqa: E402
from generation.schema import validate  # noqa: E402

CHUNKS = ROOT / "data" / "chunks"
FAIL = ("schema", "has_citations", "citation_ids", "context_membership", "quotes_verbatim",
        "abstain_has_no_citations", "empco_rule", "abstention", "required_facts", "required_gold", "disclaimer")
WARN = ("amending_or_recital_only", "language", "language_field")
METRIC = ("runtime_verified",)
SEVERITY = {**{k: "fail" for k in FAIL}, **{k: "warn" for k in WARN}, **{k: "metric" for k in METRIC}}
ALL_CHECKS = FAIL + WARN + METRIC

_corpus = {}


def corpus(lang, chunks_dir=CHUNKS):
    """{chunk_id: row} and {parent_id: [chunk_id]} for one language."""
    key = (str(chunks_dir), lang)
    if key not in _corpus:
        by_chunk, by_parent = {}, {}
        for fw in ("ppwr", "ucpd", "empco"):
            f = Path(chunks_dir) / fw / f"{lang}.jsonl"
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        by_chunk[r["chunk_id"]] = r
                        by_parent.setdefault(r["parent_article_id"], []).append(r["chunk_id"])
        _corpus[key] = (by_chunk, by_parent)
    return _corpus[key]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_run(path):
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines or lines[0].get("type") != "header":
        raise ValueError(f"{path}: first line must be a header record")
    return lines[0], [r for r in lines[1:] if r.get("type") == "answer"]


def load_questions(path):
    return {json.loads(l)["qid"]: json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()}


def resolve_questions(header, questions_arg, allow_mismatch):
    """Return (path, hash_mismatch_flag). Raises SystemExit-style ValueError when refused."""
    qpath = Path(questions_arg) if questions_arg else ROOT / header["questions_path"]
    if not qpath.exists():
        raise ValueError(f"questions file not found: {qpath}")
    mismatch = sha256(qpath) != header.get("questions_sha256")
    if mismatch and not allow_mismatch:
        raise ValueError(f"question-file sha256 differs from the run header ({qpath}); the run was made on a different "
                         f"file. Re-run, or pass --allow-hash-mismatch to check anyway (flagged).")
    return qpath, mismatch


def _res(ok, detail=""):
    return {"ok": bool(ok), "detail": detail}


def _from(cr):
    return _res(cr.ok, cr.detail)


def check_record(rec, q, chunks_dir=CHUNKS):
    """Return {check_name: {ok, detail}} for one answer record and its question record."""
    r = rec["result"]
    lang = q["lang"]
    out = {}
    status = r.get("status")
    by_chunk, by_parent = corpus(lang, chunks_dir)
    abstained = bool(r.get("abstained"))
    exp = q.get("expected_behavior")

    if status == "error":
        return {"schema": _res(False, "generation status=error: " + "; ".join(r.get("warnings") or []))}
    out["runtime_verified"] = _res(status == "verified" or abstained, f"status={status}")
    out["abstention"] = _from(C.abstention_matches(abstained, exp))
    out["disclaimer"] = _res(DISCLAIMER[lang] in (r.get("final_text") or ""), "disclaimer text not in final_text")

    if status == "refused_gate":          # no LLM output exists: only abstention/disclaimer apply
        return out

    obj = {"language": r.get("model_language") or lang, "abstain": abstained,
           "abstain_reason": (r.get("abstain_reason") or "") if abstained else "",
           "answer": r.get("answer", ""), "plain_explanation": r.get("plain_explanation", ""),
           "citations": r.get("citations", []), "confidence": r.get("confidence") or "low",
           "caveats": r.get("caveats", [])}
    out["schema"] = _from(C.schema_valid(obj))
    if not out["schema"]["ok"]:
        return out
    cits = obj["citations"]
    out["language_field"] = _res(obj["language"] == lang, f"model said {obj['language']}")
    if abstained:
        out["abstain_has_no_citations"] = _res(not cits, "abstain with citations")
        return out

    out["has_citations"] = _from(C.has_citations(obj))
    bad = []
    for c in cits:
        pid, cid = c["parent_id"], c["chunk_id"]
        if c["id"] != pid:
            bad.append(f"id {c['id']!r} != parent_id {pid!r}")
        elif pid not in by_parent:
            bad.append(f"{pid} is not a parent_article_id in the {lang} corpus")
        elif cid not in by_chunk or by_chunk[cid]["parent_article_id"] != pid:
            bad.append(f"chunk {cid!r} does not exist under {pid} ({lang})")
    out["citation_ids"] = _res(not bad, "; ".join(bad))
    out["context_membership"] = _from(C.context_membership(cits, r.get("context_ids", []), r.get("context_chunk_ids", [])))
    out["quotes_verbatim"] = _from(C.quotes_verbatim(cits, {c["chunk_id"]: by_chunk[c["chunk_id"]]["text"]
                                                           for c in cits if c["chunk_id"] in by_chunk}))
    cited = {c["parent_id"] for c in cits}
    issues = []
    cat = q.get("category")
    if cat == "empco_via_ucpd" and not any(p.startswith("ucpd:") for p in cited):
        issues.append("empco_via_ucpd answer cites no UCPD id" + (" (EmpCo only)" if cited else ""))
    if cat == "empco_direct" and "empco:article:4" not in cited:
        issues.append("empco_direct answer does not cite empco:article:4")
    base = C.empco_rule(cits, obj["answer"], lang, date_intent=False, empco_theme=cat == "empco_via_ucpd")
    if not base.ok:
        issues.append(base.detail)
    out["empco_rule"] = _res(not issues, "; ".join(dict.fromkeys(issues)))

    kind = {p: by_chunk[by_parent[p][0]]["part"] for p in cited if p in by_parent}
    amend = {p: bool(by_chunk[by_parent[p][0]].get("is_amending")) for p in cited if p in by_parent}
    if cited and all(kind.get(p) == "recital" for p in cited):
        out["amending_or_recital_only"] = _res(False, "all citations are recitals")
    elif cited and all(amend.get(p) for p in cited):
        out["amending_or_recital_only"] = _res(False, "all citations are amending provisions")
    else:
        out["amending_or_recital_only"] = _res(True)
    out["language"] = _from(C.language_match(obj["answer"], lang))

    mca = (q.get("answer_checks") or {}).get("must_contain_any")
    if mca:
        out["required_facts"] = _from(C.required_facts(obj["answer"], mca))
    gold = q["gold"]["required"]
    if gold:
        out["required_gold"] = _from(C.required_gold_cited(cits, gold))
    return out


def check_run(run_path, questions_arg=None, allow_mismatch=False, chunks_dir=CHUNKS):
    """Return (header, qpath, mismatch, rows) where rows = [{key, qid, variant, record, question, checks}]."""
    header, recs = load_run(run_path)
    qpath, mismatch = resolve_questions(header, questions_arg, allow_mismatch)
    qs = load_questions(qpath)
    rows = []
    for rec in recs:
        q = qs.get(rec["qid"])
        if q is None:
            raise ValueError(f"qid {rec['qid']} not in {qpath}")
        variant = rec.get("variant")
        rows.append({"key": rec["qid"] + (f"/{variant}" if variant else ""), "qid": rec["qid"], "variant": variant,
                     "record": rec, "question": q, "checks": check_record(rec, q, chunks_dir)})
    return header, qpath, mismatch, rows


def failed(checks, severity):
    return sorted(k for k, v in checks.items() if not v["ok"] and SEVERITY.get(k) == severity)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--allow-hash-mismatch", action="store_true")
    ap.add_argument("--json", default=None, help="also write per-question check results to this file")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the detail of each failed/warned check")
    a = ap.parse_args(argv)
    try:
        header, qpath, mismatch, rows = check_run(a.run, a.questions, a.allow_hash_mismatch)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 2
    if header.get("banner"):
        print(header["banner"])
    if mismatch:
        print("WARNING: question-file hash mismatch accepted via --allow-hash-mismatch")
    print(f"run: {a.run}  client={header.get('client_kind')}  questions={qpath.name}  records={len(rows)}")
    nfail = 0
    for row in rows:
        f, w = failed(row["checks"], "fail"), failed(row["checks"], "warn")
        nfail += bool(f)
        st = row["record"]["result"].get("status")
        print(f"{row['key']:<28} {row['question']['lang']} {st:<13} fail={f or '-'} warn={w or '-'}")
        if a.verbose:
            for k in f + w:
                print(f"    {k}: {row['checks'][k]['detail']}")
    print(f"records with at least one FAIL: {nfail}/{len(rows)}")
    if a.json:
        Path(a.json).write_text(json.dumps({r["key"]: r["checks"] for r in rows}, indent=1, ensure_ascii=False),
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
