#!/usr/bin/env python3
"""Validate an evaluation question file (JSONL) against the schema and the chunk corpus.

Usage:
    python evaluation/scripts/validate_gold.py [PATH] [--chunks-dir DIR] [--schema FILE]

PATH defaults to evaluation/questions/smoke_v1.draft.jsonl. Works on the draft or the
owner's smoke_v1.jsonl. Exit code 0 = no errors, 1 = errors (warnings never fail).

Checks
  1. schema: every record validates against evaluation/schema/question.schema.json
     (built-in validator for the schema subset we use, so no jsonschema dependency)
  2. qid unique
  3. pair integrity: each pair_id has exactly 2 records, opposite lang, identical gold,
     expected_frameworks, answerable, category and gold_hint
  4. gold ids exist as parent_article_id in data/chunks/<fw>/<LANG>.jsonl for the
     question's own language
  5. verified.evidence: every quote is a verbatim substring (whitespace-normalised) of
     that parent's text in the question's language; every gold.required id has evidence
  6. consistency: gold.required frameworks are within expected_frameworks; unanswerable
     questions have empty gold.required and expected_behavior=abstain, and vice versa;
     file-name rule (smoke_v1.jsonl must not hold draft records, *.draft.jsonl only drafts)
  7. warnings: answer_checks groups with no alternative present in the required gold text
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
DEFAULT_SCHEMA = ROOT / "evaluation" / "schema" / "question.schema.json"
DEFAULT_CHUNKS = ROOT / "data" / "chunks"


# ---------------------------------------------------------------- mini JSON Schema
def _type_ok(v, t):
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return True


def schema_errors(v, s, root, path="$"):
    errs = []
    if "$ref" in s:
        node = root
        for part in s["$ref"].lstrip("#/").split("/"):
            node = node[part]
        return schema_errors(v, node, root, path)
    if "type" in s and not _type_ok(v, s["type"]):
        return [f"{path}: expected {s['type']}, got {type(v).__name__}"]
    if "enum" in s and v not in s["enum"]:
        errs.append(f"{path}: {v!r} not in {s['enum']}")
    if isinstance(v, str):
        if "pattern" in s and not re.search(s["pattern"], v):
            errs.append(f"{path}: {v!r} does not match {s['pattern']}")
        if "minLength" in s and len(v) < s["minLength"]:
            errs.append(f"{path}: string shorter than {s['minLength']}")
    if isinstance(v, list):
        if "minItems" in s and len(v) < s["minItems"]:
            errs.append(f"{path}: fewer than {s['minItems']} items")
        if s.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in v}) != len(v):
            errs.append(f"{path}: items not unique")
        if "items" in s:
            for i, x in enumerate(v):
                errs += schema_errors(x, s["items"], root, f"{path}[{i}]")
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                errs.append(f"{path}: missing required '{k}'")
        props = s.get("properties", {})
        if s.get("additionalProperties") is False:
            for k in v:
                if k not in props:
                    errs.append(f"{path}: unexpected property '{k}'")
        for k, sub in props.items():
            if k in v:
                errs += schema_errors(v[k], sub, root, f"{path}.{k}")
    return errs


# ---------------------------------------------------------------- corpus
def norm(t):
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"\s+", " ", t).strip()


_corpus_cache = {}


def parent_texts(chunks_dir, fw, lang):
    """{parent_article_id: normalised concatenated text} for one framework/language."""
    key = (fw, lang)
    if key not in _corpus_cache:
        f = chunks_dir / fw / f"{lang}.jsonl"
        out = {}
        if f.exists():
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        out.setdefault(r["parent_article_id"], []).append(r["text"])
        _corpus_cache[key] = {k: norm(" ".join(v)) for k, v in out.items()}
    return _corpus_cache[key]


def fw_of(pid):
    return pid.split(":", 1)[0]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=str(DEFAULT_PATH))
    ap.add_argument("--chunks-dir", default=str(DEFAULT_CHUNKS))
    ap.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    a = ap.parse_args()

    path, chunks_dir = Path(a.path), Path(a.chunks_dir)
    schema = json.loads(Path(a.schema).read_text(encoding="utf-8"))
    errors, warnings = [], []

    if not path.exists():
        print(f"ERROR: {path} not found")
        return 1

    recs = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            recs.append((n, json.loads(line)))
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: invalid JSON ({e})")

    # 1 schema, 2 qid uniqueness
    seen = {}
    for n, r in recs:
        for e in schema_errors(r, schema, schema):
            errors.append(f"line {n} [{r.get('qid', '?')}]: schema: {e}")
        q = r.get("qid")
        if q in seen:
            errors.append(f"line {n}: duplicate qid {q} (first at line {seen[q]})")
        seen.setdefault(q, n)

    # 3 pair integrity
    pairs = {}
    for n, r in recs:
        pairs.setdefault(r.get("pair_id"), []).append((n, r))
    for pid, members in pairs.items():
        if len(members) != 2:
            errors.append(f"pair {pid}: has {len(members)} records, expected 2 "
                          f"({[m[1].get('qid') for m in members]})")
            continue
        (_, x), (_, y) = members
        if {x.get("lang"), y.get("lang")} != {"EN", "FR"}:
            errors.append(f"pair {pid}: langs must be EN and FR, got {x.get('lang')}/{y.get('lang')}")
        for fld in ("answerable", "category", "gold_hint"):
            if x.get(fld) != y.get(fld):
                errors.append(f"pair {pid}: '{fld}' differs between {x.get('qid')} and {y.get('qid')}")
        gx, gy = x.get("gold", {}), y.get("gold", {})
        for k in ("required", "acceptable"):
            if sorted(gx.get(k, [])) != sorted(gy.get(k, [])):
                errors.append(f"pair {pid}: gold.{k} differs between {x.get('qid')} and {y.get('qid')}")
        if sorted(x.get("expected_frameworks", [])) != sorted(y.get("expected_frameworks", [])):
            errors.append(f"pair {pid}: expected_frameworks differ between {x.get('qid')} and {y.get('qid')}")

    # 4-7 per-record checks
    for n, r in recs:
        qid, lang = r.get("qid", "?"), r.get("lang")
        if not isinstance(r.get("gold"), dict) or lang not in ("EN", "FR"):
            continue  # already reported by schema
        tag = f"line {n} [{qid}]"
        gold = r["gold"]
        all_ids = list(gold.get("required", [])) + list(gold.get("acceptable", []))
        if set(gold.get("required", [])) & set(gold.get("acceptable", [])):
            errors.append(f"{tag}: an id is in both gold.required and gold.acceptable")
        for gid in all_ids:
            if gid not in parent_texts(chunks_dir, fw_of(gid), lang):
                errors.append(f"{tag}: gold id {gid} is not a parent_article_id in "
                              f"{chunks_dir.name}/{fw_of(gid)}/{lang}.jsonl")
        ev = (r.get("verified") or {}).get("evidence", [])
        ev_ids = set()
        for e in ev:
            eid, quote = e.get("id"), e.get("quote", "")
            ev_ids.add(eid)
            txt = parent_texts(chunks_dir, fw_of(eid), lang).get(eid) if eid else None
            if txt is None:
                errors.append(f"{tag}: evidence id {eid} not found in {lang} corpus")
            elif norm(quote) not in txt:
                errors.append(f"{tag}: evidence quote not found verbatim in {eid} ({lang}): {quote!r}")
            if eid not in all_ids:
                errors.append(f"{tag}: evidence id {eid} is not listed in gold")
        for gid in gold.get("required", []):
            if gid not in ev_ids:
                errors.append(f"{tag}: required gold {gid} has no verified.evidence")

        # 6 consistency
        fws = set(r.get("expected_frameworks", []))
        for gid in gold.get("required", []):
            if fw_of(gid) not in fws:
                errors.append(f"{tag}: required gold {gid} framework not in expected_frameworks {sorted(fws)}")
        if r.get("answerable") is False:
            if gold.get("required"):
                errors.append(f"{tag}: answerable=false but gold.required is not empty")
            if r.get("expected_behavior") != "abstain":
                errors.append(f"{tag}: answerable=false requires expected_behavior=abstain")
            if r.get("category") != "out_of_scope":
                errors.append(f"{tag}: answerable=false requires category=out_of_scope")
        elif r.get("answerable") is True:
            if not gold.get("required"):
                errors.append(f"{tag}: answerable=true but gold.required is empty")
            if r.get("expected_behavior") != "answer":
                errors.append(f"{tag}: answerable=true requires expected_behavior=answer")

        # 7 answer_checks sanity (warning only)
        req_text = " ".join(parent_texts(chunks_dir, fw_of(g), lang).get(g, "") for g in gold.get("required", [])).lower()
        for grp in (r.get("answer_checks") or {}).get("must_contain_any", []):
            if not any(norm(alt).lower() in req_text for alt in grp):
                warnings.append(f"{tag}: answer_checks group {grp} has no alternative present in required gold text")

        # file-name rule
        rv = r.get("review")
        if path.name == "smoke_v1.jsonl" and rv == "draft":
            errors.append(f"{tag}: review=draft is not allowed in the owner file smoke_v1.jsonl")
        if path.name.endswith(".draft.jsonl") and rv != "draft":
            errors.append(f"{tag}: records in a .draft.jsonl file must have review=draft (got {rv!r})")

    langs = {}
    for _, r in recs:
        langs[r.get("lang")] = langs.get(r.get("lang"), 0) + 1
    print(f"file: {path}")
    print(f"records: {len(recs)}  pairs: {len(pairs)}  by lang: {langs}")
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    print(f"result: {'FAIL' if errors else 'OK'} ({len(errors)} errors, {len(warnings)} warnings)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
