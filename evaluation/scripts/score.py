#!/usr/bin/env python3
"""Score a retrieval run (stdlib only; no embedding model needed).

    python evaluation/scripts/score.py RUN_ID [--questions PATH] [--out evaluation/reports/<UTC>_summary.json]

RUN_ID is the timestamp prefix of evaluation/runs/<RUN_ID>_<mode>_<amend|noamend>.jsonl.
Questions default to the path recorded in the run header; its sha256 must match.
Writes <UTC>_summary.json (metrics + per-question detail). report_failures.py adds the
failure list and writes the .md. Deterministic (bootstrap seed 0).

All metrics are parent-article level, in-scope (answerable) questions unless stated.
Strict scoring: gold is never changed by amending relationships. 'alias credit'
(run A only, reported separately): empco:annex:1 ~ ucpd:annex:I;
empco:article:1 ~ ucpd:article:2, :6, :7; empco:article:2 has no alias.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "evaluation" / "runs"
REPORTS = ROOT / "evaluation" / "reports"
BANNER = "PRELIMINARY: draft questions, scores may be inflated, n=20, descriptive only"
KS = (1, 3, 5, 10)
# gold id -> retrieved ids that earn alias credit for it
ALIAS = {"ucpd:annex:I": ["empco:annex:1"],
         "ucpd:article:2": ["empco:article:1"],
         "ucpd:article:6": ["empco:article:1"],
         "ucpd:article:7": ["empco:article:1"]}
CONFIGS = [("dense", "amend"), ("dense", "noamend"), ("hybrid", "amend"), ("hybrid", "noamend")]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def boot_ci(vals, B=2000, seed=0):
    if not vals:
        return [None, None]
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(ms[int(0.025 * B)], 3), round(ms[int(0.975 * B) - 1], 3)]


def mean(v):
    return sum(v) / len(v) if v else None


def pct(sorted_v, p):
    if not sorted_v:
        return None
    x = (len(sorted_v) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (x - lo)


def prop(vals):
    """vals of 0/1 -> {mean, k, n, wilson}."""
    n, k = len(vals), int(sum(vals))
    return {"mean": round(k / n, 3) if n else None, "k": k, "n": n, "wilson95": wilson(k, n)}


def first_rank(ids, targets):
    for i, pid in enumerate(ids, 1):
        if pid in targets:
            return i
    return None


def score_config(qs, res, alias_on):
    ids_of = {q["qid"]: [h["parent_id"] for h in res[q["qid"]]["hits"]] for q in qs}
    per_q, ins = {}, [q for q in qs if q["answerable"]]
    for q in qs:
        r = res[q["qid"]]
        ids = ids_of[q["qid"]]
        must, acc = set(q["gold"]["required"]), set(q["gold"]["acceptable"])
        d = {"qid": q["qid"], "lang": q["lang"], "pair_id": q["pair_id"], "category": q["category"],
             "answerable": q["answerable"], "top1_dense_cosine": r["top1_dense_cosine"],
             "top5": [(h["parent_id"], h["framework"], round(h["score"], 5), round(h["dense_cosine"], 4),
                       h["is_amending"]) for h in r["hits"][:5]]}
        if q["answerable"]:
            rk = first_rank(ids, must)
            rkl = first_rank(ids, must | acc)
            d["rank_must"], d["rank_loose"] = rk, rkl
            d["recall@5"] = len(must & set(ids[:5])) / len(must)
            if alias_on:
                eq = set(must)
                for g in must:
                    eq |= set(ALIAS.get(g, []))
                d["rank_alias"] = first_rank(ids, eq)
                d["recall_alias@5"] = len({g for g in must if g in ids[:5] or
                                          any(a in ids[:5] for a in ALIAS.get(g, []))}) / len(must)
            exp = set(q["expected_frameworks"])
            fws = [h["framework"] for h in r["hits"]]
            d["route_top1"] = int(bool(fws) and fws[0] in exp)
            d["route_top3_share"] = (sum(f in exp for f in fws[:3]) / len(fws[:3])) if fws else 0.0
            # amending leak: amending parent above first must hit (or any amending in top10 if no must hit)
            lim = rk if rk else len(r["hits"]) + 1
            d["amending_above_must"] = [h["parent_id"] for h in r["hits"] if h["rank"] < lim and h["is_amending"]]
            d["leak"] = int(bool(d["amending_above_must"]))
        per_q[q["qid"]] = d

    def metr(sub):
        m = {"n": len(sub)}
        for k in KS:
            m[f"hit@{k}"] = prop([int(d["rank_must"] is not None and d["rank_must"] <= k) for d in sub])
            m[f"hit_loose@{k}"] = prop([int(d["rank_loose"] is not None and d["rank_loose"] <= k) for d in sub])
        mr = [1 / d["rank_must"] if d["rank_must"] else 0.0 for d in sub]
        ml = [1 / d["rank_loose"] if d["rank_loose"] else 0.0 for d in sub]
        m["mrr"] = {"mean": round(mean(mr), 3) if sub else None, "bootstrap95": boot_ci(mr)}
        m["mrr_loose"] = {"mean": round(mean(ml), 3) if sub else None, "bootstrap95": boot_ci(ml)}
        m["strict_recall@5"] = round(mean([d["recall@5"] for d in sub]), 3) if sub else None
        if alias_on:
            for k in (1, 3, 5, 10):
                m[f"hit_alias@{k}"] = prop([int(d["rank_alias"] is not None and d["rank_alias"] <= k) for d in sub])
            m["alias_recall@5"] = round(mean([d["recall_alias@5"] for d in sub]), 3) if sub else None
            ma = [1 / d["rank_alias"] if d["rank_alias"] else 0.0 for d in sub]
            m["mrr_alias"] = {"mean": round(mean(ma), 3) if sub else None, "bootstrap95": boot_ci(ma)}
        m["routing_top1"] = prop([d["route_top1"] for d in sub])
        m["routing_top3_share"] = round(mean([d["route_top3_share"] for d in sub]), 3) if sub else None
        m["amending_leak"] = prop([d["leak"] for d in sub])
        return m

    sub_in = [per_q[q["qid"]] for q in ins]
    out = {"all_in_scope": metr(sub_in),
           "EN": metr([d for d in sub_in if d["lang"] == "EN"]),
           "FR": metr([d for d in sub_in if d["lang"] == "FR"]),
           "excl_empco_direct": metr([d for d in sub_in if d["category"] != "empco_direct"])}

    # parity
    pairs = {}
    for d in sub_in:
        pairs.setdefault(d["pair_id"], {})[d["lang"]] = d
    par, diffs, jac, plist = [], [], [], []
    for pid, t in sorted(pairs.items()):
        if len(t) != 2:
            continue
        en, fr = t["EN"], t["FR"]
        h5 = int(en["rank_must"] is not None and en["rank_must"] <= 5 and
                 fr["rank_must"] is not None and fr["rank_must"] <= 5)
        par.append(h5)
        rd = abs(en["rank_must"] - fr["rank_must"]) if en["rank_must"] and fr["rank_must"] else None
        if rd is not None:
            diffs.append(rd)
        a = {x[0] for x in en["top5"]}
        b = {x[0] for x in fr["top5"]}
        j = len(a & b) / len(a | b) if a | b else 1.0
        jac.append(j)
        plist.append({"pair_id": pid, "parity_hit@5": h5, "rank_EN": en["rank_must"],
                      "rank_FR": fr["rank_must"], "abs_rank_diff": rd, "jaccard_top5": round(j, 3)})
    out["parity"] = {"n_pairs": len(par), "parity_hit@5": prop(par),
                     "mean_abs_rank_diff_when_both_hit_top10": round(mean(diffs), 3) if diffs else None,
                     "n_pairs_both_ranked": len(diffs), "mean_jaccard_top5": round(mean(jac), 3) if jac else None,
                     "pairs": plist}
    # out of scope vs in-scope distribution of top1 dense cosine
    iv = sorted(d["top1_dense_cosine"] for d in sub_in if d["top1_dense_cosine"] is not None)
    out["out_of_scope"] = {
        "per_question": {q["qid"]: {"lang": q["lang"], "top1_dense_cosine": per_q[q["qid"]]["top1_dense_cosine"],
                                    "top5": per_q[q["qid"]]["top5"]} for q in qs if not q["answerable"]},
        "in_scope_top1_dense_cosine": {"n": len(iv), "min": pct(iv, 0), "p10": pct(iv, .1),
                                       "median": pct(iv, .5), "max": pct(iv, 1)},
        "note": "descriptive only; no threshold proposed with 2 out-of-scope questions"}
    return out, per_q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs, headers = {}, {}
    for mode, am in CONFIGS:
        f = RUNS / f"{a.run_id}_{mode}_{am}.jsonl"
        if not f.exists():
            print(f"ERROR: {f} missing")
            return 1
        lines = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        headers[(mode, am)] = lines[0]
        runs[(mode, am)] = {r["qid"]: r for r in lines[1:]}
    h0 = headers[CONFIGS[0]]
    if len({(h["questions_sha256"], h["index_manifest_sha256"]) for h in headers.values()}) != 1:
        print("ERROR: runs disagree on question/index hash")
        return 1
    qpath = Path(a.questions) if a.questions else ROOT / h0["questions_path"]
    if sha256(qpath) != h0["questions_sha256"]:
        print(f"ERROR: {qpath} sha256 differs from the run header (question file changed since the run)")
        return 1
    qs = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    prelim = h0["preliminary"]

    summary = {"banner": BANNER if prelim else None, "run_id": a.run_id,
               "scored_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "questions_path": str(qpath.relative_to(ROOT)) if qpath.is_relative_to(ROOT) else str(qpath),
               "questions_sha256": h0["questions_sha256"], "index_manifest_sha256": h0["index_manifest_sha256"],
               "n_questions": len(qs), "n_in_scope": sum(q["answerable"] for q in qs),
               "alias_map": ALIAS,
               "definitions": {
                   "hit@k": "any gold.required parent in top k parents (collapsed); loose adds gold.acceptable",
                   "mrr": "1/rank of first required parent within top 10, else 0",
                   "amending_leak": "in-scope question where an is_amending parent ranks above the first required hit "
                                    "(if no required hit in top 10, any amending parent in top 10 counts)",
                   "ci": "Wilson 95% for proportions, bootstrap (2000, seed 0) for MRR; descriptive, n small"},
               "configs": {}, "per_question": {}}
    for mode, am in CONFIGS:
        m, pq = score_config(qs, runs[(mode, am)], alias_on=(am == "amend"))
        summary["configs"][f"{mode}_{am}"] = m
        summary["per_question"][f"{mode}_{am}"] = pq
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else REPORTS / f"{a.run_id}_summary.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    if prelim:
        print(BANNER)
    for k, m in summary["configs"].items():
        x = m["all_in_scope"]
        print(f"{k:16s} hit@1={x['hit@1']['mean']} @3={x['hit@3']['mean']} @5={x['hit@5']['mean']} "
              f"@10={x['hit@10']['mean']} mrr={x['mrr']['mean']} route1={x['routing_top1']['mean']} "
              f"leak={x['amending_leak']['mean']} parity@5={m['parity']['parity_hit@5']['mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
