#!/usr/bin/env python3
"""List every miss at k=5 with a likely cause and write the Markdown report.

    python evaluation/scripts/report_failures.py RUN_ID [--questions PATH]

Reads evaluation/reports/<RUN_ID>_summary.json (from score.py) and the question file;
adds a 'failures' key to that summary and writes evaluation/reports/<RUN_ID>_summary.md.
Stdlib only. Cause heuristics (first match is primary; all matching are kept as flags):
  amending_duplicate       an is_amending parent that aliases a required gold id is in the top 5
  recital_outranks_article required gold is an article/annex and a recital ranks above it
                           (or the required gold is absent and a recital is in the top 5)
  wrong_framework          top-1 parent framework not in expected_frameworks
  annex_granularity        required gold is an annex (whole annex is one parent; the relevant
                           point is a small part of a long text)
  out_of_scope_false_accept  NOT assigned: retrieval-only run cannot abstain, no threshold exists;
                           out-of-scope top-5 are listed descriptively instead
  other
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "evaluation" / "reports"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ALIAS, CONFIGS  # noqa: E402

KIND = lambda pid: pid.split(":")[1]


def causes(q, d):
    must = set(q["gold"]["required"])
    top = [t[0] for t in d["top5"]]
    fws = [t[1] for t in d["top5"]]
    amend = {t[0] for t in d["top5"] if t[4]}
    flags = []
    alias_ids = {a for g in must for a in ALIAS.get(g, [])}
    if amend & alias_ids:
        flags.append("amending_duplicate")
    must_kinds = {KIND(g) for g in must}
    rk = d["rank_must"]
    lim = rk if rk else 6
    if must_kinds & {"article", "annex"} and any(KIND(p) == "recital" for p in top[:lim - 1]):
        flags.append("recital_outranks_article")
    if fws and fws[0] not in q["expected_frameworks"]:
        flags.append("wrong_framework")
    if "annex" in must_kinds:
        flags.append("annex_granularity")
    return (flags[0] if flags else "other"), flags


def fmt(p):
    if not p or p.get("mean") is None:
        return "n/a"
    return f"{p['mean']:.2f} [{p['wilson95'][0]:.2f}-{p['wilson95'][1]:.2f}] ({p['k']}/{p['n']})"


def fmtm(m):
    return f"{m['mean']:.2f} [{m['bootstrap95'][0]:.2f}-{m['bootstrap95'][1]:.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--questions", default=None)
    a = ap.parse_args()
    sp = REPORTS / f"{a.run_id}_summary.json"
    S = json.loads(sp.read_text(encoding="utf-8"))
    qpath = Path(a.questions) if a.questions else ROOT / S["questions_path"]
    qs = {r["qid"]: r for r in map(json.loads, filter(str.strip, qpath.read_text(encoding="utf-8").splitlines()))}
    banner = S["banner"]

    failures = {}
    for cfg, pq in S["per_question"].items():
        lst = []
        for qid, d in pq.items():
            q = qs[qid]
            if not q["answerable"]:
                continue
            if d["rank_must"] is None or d["rank_must"] > 5:
                c, flags = causes(q, d)
                lst.append({"qid": qid, "lang": q["lang"], "question": q["question"],
                            "gold_required": q["gold"]["required"], "gold_acceptable": q["gold"]["acceptable"],
                            "rank_must": d["rank_must"], "rank_alias": d.get("rank_alias"),
                            "top5": [{"parent_id": t[0], "framework": t[1], "score": t[2],
                                      "dense_cosine": t[3], "is_amending": t[4]} for t in d["top5"]],
                            "likely_cause": c, "cause_flags": flags})
        failures[cfg] = lst
    S["failures"] = failures
    sp.write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")

    C = S["configs"]
    names = [f"{m}_{a_}" for m, a_ in CONFIGS]
    L = []
    if banner:
        L += [f"**{banner}**", ""]
    L += [f"# Retrieval evaluation summary, run {S['run_id']}", "",
          f"- questions: `{S['questions_path']}` (sha256 `{S['questions_sha256'][:16]}...`), "
          f"{S['n_questions']} records, {S['n_in_scope']} in scope (answerable)",
          f"- index manifest sha256 `{S['index_manifest_sha256'][:16]}...` (bge-m3, same-language retrieval, "
          "frameworks=None, collapsed to parent articles, k_max=10)",
          "- CIs: Wilson 95% for proportions, bootstrap 95% for MRR. Descriptive, n=18 in scope: one question = 5.6 points.",
          "- Configs: `amend` = include_amending=True (run A), `noamend` = False (run B). Strict scoring never changes gold.",
          ""]

    def table(title, rows, mode_cols):
        L.append(f"### {title}")
        L.append("")
        L.append("| metric | " + " | ".join(mode_cols) + " |")
        L.append("|---|" + "---|" * len(mode_cols))
        for label, fn in rows:
            L.append(f"| {label} | " + " | ".join(fn(C[c]) for c in mode_cols) + " |")
        L.append("")

    A = lambda k: (lambda m: m["all_in_scope"][k])
    rows = []
    for k in (1, 3, 5, 10):
        rows.append((f"Hit@{k} (strict)", lambda m, k=k: fmt(m["all_in_scope"][f"hit@{k}"])))
    for k in (1, 3, 5, 10):
        rows.append((f"Hit@{k} (loose: must or acceptable)", lambda m, k=k: fmt(m["all_in_scope"][f"hit_loose@{k}"])))
    rows += [("MRR (strict)", lambda m: fmtm(m["all_in_scope"]["mrr"])),
             ("MRR (loose)", lambda m: fmtm(m["all_in_scope"]["mrr_loose"])),
             ("strict recall@5", lambda m: f"{m['all_in_scope']['strict_recall@5']:.2f}"),
             ("routing: top-1 framework in expected", lambda m: fmt(m["all_in_scope"]["routing_top1"])),
             ("routing: share of top-3 in expected", lambda m: f"{m['all_in_scope']['routing_top3_share']:.2f}"),
             ("amending leak rate", lambda m: fmt(m["all_in_scope"]["amending_leak"])),
             ("parity_hit@5 (9 in-scope pairs)", lambda m: fmt(m["parity"]["parity_hit@5"])),
             ("mean abs rank diff EN/FR (both ranked)", lambda m: f"{m['parity']['mean_abs_rank_diff_when_both_hit_top10']} (n={m['parity']['n_pairs_both_ranked']})"),
             ("mean Jaccard of top-5 parent sets", lambda m: f"{m['parity']['mean_jaccard_top5']}")]
    L += ["## Metrics, both modes", ""]
    table("Dense", rows, ["dense_amend", "dense_noamend"])
    table("Hybrid (BM25 + dense, RRF k=60)", rows, ["hybrid_amend", "hybrid_noamend"])

    L += ["### By language (Hit@5 strict, MRR strict)", "",
          "| config | EN Hit@5 | FR Hit@5 | EN MRR | FR MRR |", "|---|---|---|---|---|"]
    for c in names:
        L.append(f"| {c} | {fmt(C[c]['EN']['hit@5'])} | {fmt(C[c]['FR']['hit@5'])} | "
                 f"{fmtm(C[c]['EN']['mrr'])} | {fmtm(C[c]['FR']['mrr'])} |")
    L += ["", "### Parity per pair", "",
          "| pair | " + " | ".join(f"{c} (EN/FR rank, J5)" for c in names) + " |", "|---|" + "---|" * 4]
    for i, p in enumerate(C[names[0]]["parity"]["pairs"]):
        row = []
        for c in names:
            pp = C[c]["parity"]["pairs"][i]
            row.append(f"{pp['rank_EN']}/{pp['rank_FR']}, {pp['jaccard_top5']}")
        L.append(f"| {p['pair_id']} | " + " | ".join(row) + " |")
    L += ["", "(rank = first required parent in top 10, None = absent. J5 = Jaccard of the EN and FR top-5 parent sets. "
          "The out-of-scope pair is excluded.)", ""]

    L += ["## Out-of-scope questions (descriptive only, no threshold proposed)", "",
          "| config | " + " | ".join(f"{q} top1 cosine" for q in C[names[0]]["out_of_scope"]["per_question"]) +
          " | in-scope top1 cosine min / p10 / median / max |", "|---|---|---|---|"]
    for c in names:
        o = C[c]["out_of_scope"]
        d = o["in_scope_top1_dense_cosine"]
        L.append(f"| {c} | " + " | ".join(f"{v['top1_dense_cosine']:.3f}" for v in o["per_question"].values()) +
                 f" | {d['min']:.3f} / {d['p10']:.3f} / {d['median']:.3f} / {d['max']:.3f} |")
    L += ["", "Top-5 returned for the out-of-scope questions (hybrid_amend):", ""]
    for qid, v in C["hybrid_amend"]["out_of_scope"]["per_question"].items():
        L.append(f"- {qid} ({v['lang']}): " + ", ".join(f"{t[0]} ({t[3]:.2f})" for t in v["top5"]))
    L += ["", "A retrieval-only run cannot abstain, so `out_of_scope_false_accept` is not assigned. "
          "The top-1 cosines are only a signal for a later refusal threshold.", ""]

    L += ["## Amending analysis", "",
          "| mode | strict recall@5 A (amend) | strict recall@5 B (noamend) | Hit@5 A | Hit@5 B | alias recall@5 (A only) | alias Hit@5 (A only) | leak rate A | leak A excl. empco_direct |",
          "|---|---|---|---|---|---|---|---|---|"]
    for mo in ("dense", "hybrid"):
        a_, b_ = C[f"{mo}_amend"], C[f"{mo}_noamend"]
        L.append(f"| {mo} | {a_['all_in_scope']['strict_recall@5']:.2f} | {b_['all_in_scope']['strict_recall@5']:.2f} | "
                 f"{fmt(a_['all_in_scope']['hit@5'])} | {fmt(b_['all_in_scope']['hit@5'])} | "
                 f"{a_['all_in_scope']['alias_recall@5']:.2f} | {fmt(a_['all_in_scope']['hit_alias@5'])} | "
                 f"{fmt(a_['all_in_scope']['amending_leak'])} | {fmt(a_['excl_empco_direct']['amending_leak'])} |")
    L += ["", "Alias credit (run A only): `empco:annex:1` counts as `ucpd:annex:I`; `empco:article:1` counts as "
          "`ucpd:article:2/6/7`; `empco:article:2` has no alias. Leak = an is_amending parent ranks above the first "
          "required hit (or any amending parent in the top 10 when there is no required hit). In run B the leak is 0 by construction.", ""]
    L += ["Questions with an amending parent above the first required hit (run A):", ""]
    for c in ("dense_amend", "hybrid_amend"):
        items = [f"{qid}: {','.join(d['amending_above_must'])}" for qid, d in S["per_question"][c].items()
                 if d.get("leak")]
        L.append(f"- {c}: " + ("; ".join(items) if items else "none"))
    L.append("")

    L += ["## Failures at k=5 (required gold not in top 5 parents), every question listed", ""]
    for c in names:
        fl = failures[c]
        L += [f"### {c}: {len(fl)} miss(es)", ""]
        if not fl:
            L += ["none", ""]
        for f in fl:
            L += [f"**{f['qid']}** ({f['lang']}) cause: `{f['likely_cause']}` (flags: {', '.join(f['cause_flags']) or 'none'})",
                  f"- question: {f['question']}",
                  f"- gold required: {', '.join(f['gold_required'])}; acceptable: {', '.join(f['gold_acceptable']) or 'none'}",
                  f"- rank of first required: {f['rank_must']}; alias rank: {f['rank_alias']}",
                  "- top 5: " + "; ".join(f"{t['parent_id']} [{t['framework']}{', amending' if t['is_amending'] else ''}] "
                                          f"score={t['score']} cos={t['dense_cosine']}" for t in f["top5"]), ""]

    L += ["## What this does and does not tell us", "",
          "- It tells us whether the pipeline finds the right article for 18 hand-checked questions, whether EN and FR behave alike, "
          "and where the EmpCo/UCPD overlap causes trouble (a visible pattern in the failures above).",
          "- It does not support ranking dense against hybrid or amending on/off when they differ by one or two questions "
          "(each question is 5.6 points; the Wilson intervals are wide and overlap).",
          "- The questions are agent drafts verified against the corpus by the same agent family; they may be easier and "
          "closer to the article wording than real user questions, so scores may be inflated (hence PRELIMINARY).",
          "- Only 2 out-of-scope questions and 1 pair per theme: no refusal threshold can be derived, no per-category claims.",
          "- Article-level gold hides annex-point granularity: ucpd:annex:I hits do not show that the right point (2a, 4c) was retrievable.",
          "- This is retrieval only: no answer quality, no abstention behaviour, no citation correctness.", ""]
    mdp = REPORTS / f"{a.run_id}_summary.md"
    mdp.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {mdp} and updated {sp}")
    for c in names:
        print(c, [(f['qid'], f['likely_cause']) for f in failures[c]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
