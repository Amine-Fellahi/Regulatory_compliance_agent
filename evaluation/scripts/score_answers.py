#!/usr/bin/env python3
"""Score an answers run (stdlib only): applies check_answers.py, then aggregates.

    python3 evaluation/scripts/score_answers.py RUN.jsonl [--questions PATH] [--allow-hash-mismatch]
                                                [--out-dir evaluation/reports]

Writes <out-dir>/<UTC>_answers_summary.json and .md (the .md starts with a banner). Same question-hash rule as
check_answers.py. Definitions:
  per-check pass rate   ok / applicable records (checks that do not apply to a record are not counted)
  refusal rate          abstained (gate or LLM) / all questions
  false-refusal rate    answerable question abstained / answerable questions
  false-accept rate     out-of-scope question answered / out-of-scope questions
  clean answer          no check with severity 'fail' failed (an abstention that matches expectation is clean)
  pair agreement        both EN/FR twins of a pair_id are clean
With n=20 every rate is descriptive; a single question moves a rate by 5 points.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_answers as CA  # noqa: E402

ROOT = CA.ROOT
REPORTS = ROOT / "evaluation" / "reports"
BANNER_MOCK = ("MOCK RUN: the answers are canned by MockClient, so these numbers test the harness, "
               "NOT answer quality.")


def banner(header, n):
    if header.get("client_kind") == "mock":
        b = BANNER_MOCK
    elif header.get("client_kind") == "ollama":
        b = ("LOCAL MODEL RUN: small local model, PRELIMINARY: these numbers are not a statement about answer "
             "quality of any production model.")
        if header.get("local_profile"):
            b += " LOCAL PROFILE (top_k 3, context ~3500 tokens)."
    elif header.get("client_kind") == "handwritten":
        b = "SELFTEST: hand-written answers, these numbers test the checker, NOT any model."
    else:
        b = ""
    if header.get("preliminary"):
        b = (b + " " if b else "") + f"PRELIMINARY: draft questions, n={n}."
    return b


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None}


def clean(row):
    return not CA.failed(row["checks"], "fail")


def group_table(rows):
    n = len(rows)
    return {"n": n, "clean": rate(sum(clean(r) for r in rows), n),
            "abstained": rate(sum(bool(r["record"]["result"].get("abstained")) for r in rows), n),
            "any_fail": rate(sum(not clean(r) for r in rows), n)}


def summarise(header, rows, qpath, mismatch):
    n = len(rows)
    per_check = {}
    for name in CA.ALL_CHECKS:
        app = [r for r in rows if name in r["checks"]]
        per_check[name] = {"severity": CA.SEVERITY[name], **rate(sum(r["checks"][name]["ok"] for r in app), len(app))}
    res = [r["record"]["result"] for r in rows]
    inscope = [r for r in rows if r["question"]["answerable"]]
    oos = [r for r in rows if not r["question"]["answerable"]]
    ab = lambda r: bool(r["record"]["result"].get("abstained"))  # noqa: E731
    by = {}
    for x in res:
        if x.get("abstained"):
            by[x.get("abstained_by") or "unknown"] = by.get(x.get("abstained_by") or "unknown", 0) + 1
    pairs = {}
    for r in rows:
        pairs.setdefault(r["record"].get("pair_id") or r["question"]["pair_id"], []).append(r)
    both = sum(len(m) == 2 and all(clean(x) for x in m) for m in pairs.values())
    one = sum(len(m) == 2 and sum(clean(x) for x in m) == 1 for m in pairs.values())
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    for x in res:
        for k in usage:
            usage[k] += int((x.get("usage") or {}).get(k, 0) or 0)
    return {
        "banner": banner(header, n), "run_id": header.get("run_id"), "client_kind": header.get("client_kind"),
        "model_id": header.get("model_id"), "questions_path": str(qpath.relative_to(ROOT)) if qpath.is_relative_to(ROOT) else str(qpath),
        "questions_sha256": header.get("questions_sha256"), "hash_mismatch_accepted": mismatch,
        "index_manifest_sha256": header.get("index_manifest_sha256"),
        "system_prompt_sha256": header.get("system_prompt_sha256"), "n": n,
        "gate_floor_calibrated": (header.get("config") or {}).get("gate_floor_calibrated"),
        "gate_floor": (header.get("config") or {}).get("gate_floor"),
        "per_check_pass_rate": per_check,
        "refusal_rate": rate(sum(map(ab, rows)), n),
        "false_refusal_rate": rate(sum(ab(r) for r in inscope), len(inscope)),
        "false_accept_rate": rate(sum(not ab(r) for r in oos), len(oos)),
        "abstention_split": {"gate": by.get("gate", 0), "llm": by.get("llm", 0), **{k: v for k, v in by.items() if k not in ("gate", "llm")}},
        "clean_answers": rate(sum(map(clean, rows)), n),
        "runtime_status_counts": {s: sum(x.get("status") == s for x in res) for s in sorted({x.get("status") for x in res}, key=str)},
        "by_category": {c: group_table([r for r in rows if r["question"]["category"] == c])
                        for c in sorted({r["question"]["category"] for r in rows})},
        "by_language": {l: group_table([r for r in rows if r["question"]["lang"] == l]) for l in ("EN", "FR")},
        "pair_agreement": {"pairs": len(pairs), "both_clean": both, "one_clean": one,
                           "neither_clean": len(pairs) - both - one},
        "cost_usage": {"cost_usd_total": round(sum(float(x.get("cost_usd") or 0) for x in res), 6),
                       "cache_hits": sum(bool(x.get("cache_hit")) for x in res),
                       "models_served": sorted({str(x.get("model")) for x in res}), **usage},
        "per_question": {r["key"]: {"lang": r["question"]["lang"], "category": r["question"]["category"],
                                    "status": r["record"]["result"].get("status"),
                                    "abstained_by": r["record"]["result"].get("abstained_by"),
                                    "fail": CA.failed(r["checks"], "fail"), "warn": CA.failed(r["checks"], "warn")}
                         for r in rows},
    }


def pc(x):
    return "n/a" if x["rate"] is None else f"{x['rate']:.0%} ({x['k']}/{x['n']})"


def markdown(s):
    L = [s["banner"], "", f"# Answer evaluation summary, run {s['run_id']}", "",
         f"- client: {s['client_kind']} (model id {s['model_id']}); questions: `{s['questions_path']}` "
         f"(sha256 {str(s['questions_sha256'])[:12]}); n={s['n']}",
         f"- index manifest sha256 {str(s['index_manifest_sha256'])[:12]}; system prompt sha256 {str(s['system_prompt_sha256'])[:12]}",
         f"- gate floor {s['gate_floor']} calibrated={s['gate_floor_calibrated']} (placeholder unless True)"]
    if s["hash_mismatch_accepted"]:
        L.append("- WARNING: question-file hash mismatch accepted via --allow-hash-mismatch")
    L += ["", "## Headline", "",
          f"- clean answers (no failed check): {pc(s['clean_answers'])}",
          f"- refusal rate: {pc(s['refusal_rate'])}; false-refusal (in-scope refused): {pc(s['false_refusal_rate'])}; "
          f"false-accept (out-of-scope answered): {pc(s['false_accept_rate'])}",
          f"- abstention split: {s['abstention_split']}; runtime status counts: {s['runtime_status_counts']}",
          f"- EN/FR pair agreement (both twins clean): {s['pair_agreement']['both_clean']}/{s['pair_agreement']['pairs']} pairs "
          f"(one twin only: {s['pair_agreement']['one_clean']}, neither: {s['pair_agreement']['neither_clean']})",
          f"- cost/usage: ${s['cost_usage']['cost_usd_total']:.4f}{' (local model)' if s['client_kind'] == 'ollama' else ''}, input {s['cost_usage']['input_tokens']} tok, "
          f"output {s['cost_usage']['output_tokens']} tok, cache reads {s['cost_usage']['cache_read_input_tokens']} tok, "
          f"cache hits {s['cost_usage']['cache_hits']}, served models {s['cost_usage']['models_served']}",
          "", "## Per-check pass rate (applicable records only)", "", "| check | severity | pass |", "|---|---|---|"]
    for k, v in s["per_check_pass_rate"].items():
        L.append(f"| {k} | {v['severity']} | {pc(v)} |")
    for title, key in (("By category", "by_category"), ("By language", "by_language")):
        L += ["", f"## {title}", "", "| group | n | clean | abstained |", "|---|---|---|---|"]
        for g, t in s[key].items():
            L.append(f"| {g} | {t['n']} | {pc(t['clean'])} | {pc(t['abstained'])} |")
    L += ["", "## Per question", "", "| question | lang | category | status | failed | warned |", "|---|---|---|---|---|---|"]
    for k, v in s["per_question"].items():
        L.append(f"| {k} | {v['lang']} | {v['category']} | {v['status']} | {', '.join(v['fail']) or '-'} | {', '.join(v['warn']) or '-'} |")
    L += ["", "All rates are descriptive (small n). Nothing here is a significance claim.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--allow-hash-mismatch", action="store_true")
    ap.add_argument("--out-dir", default=str(REPORTS))
    a = ap.parse_args(argv)
    try:
        header, qpath, mismatch, rows = CA.check_run(a.run, a.questions, a.allow_hash_mismatch)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 2
    s = summarise(header, rows, qpath, mismatch)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"{stamp}_answers_summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    md = markdown(s)
    (out / f"{stamp}_answers_summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out}/{stamp}_answers_summary.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
