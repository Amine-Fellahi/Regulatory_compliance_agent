#!/usr/bin/env python3
"""Dump real retrieval results for a question file into a fixture usable by run_answers.py --retrieval-fixture.

    PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/dump_retrieval_fixture.py QUESTIONS.jsonl OUT.json

Two-phase runs: phase 1 (this script) loads BGE-M3 once and stores retrieval; phase 2 (run_answers.py with a local
LLM) then runs without any embedding model in memory. Format (same as tests/fixtures/retrieval_fixtures.json):
{"note":..., "entries": {"<lang>|<question>": {"primary": {...}, "empco_date": {...}}}}. Hit text is dropped
(context is rebuilt from data/chunks). Uses GenConfig defaults (hybrid, amending off, top_k 5); the EmpCo date pass
is only retrieved for questions where the router fires, otherwise "empco_date" is an empty result.
Refuses to overwrite OUT. No LLM, no network.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def pack(r) -> dict:
    return {"top1_dense_cosine": r.top1_dense_cosine,
            "hits": [{"rank": h.rank, "parent_id": h.parent_id, "chunk_id": h.chunk_id, "framework": h.framework,
                      "lang": h.lang, "score": h.score, "dense_cosine": h.dense_cosine, "is_amending": h.is_amending,
                      "amends": list(h.amends), "n_chunks_matched": h.n_chunks_matched} for h in r.hits]}


def dump(questions: list, retriever, cfg, out: Path) -> int:
    from generation import routing
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists (never overwritten)")
    entries = {}
    for q in questions:
        lang, text = q["lang"], q["question"]
        primary = retriever.search(text, lang, mode=cfg.mode, top_k=cfg.top_k, frameworks=None,
                                   include_amending=cfg.include_amending)
        if routing.is_date_intent(text, lang):
            date = pack(retriever.search(text, lang, mode=cfg.mode, top_k=cfg.date_pass_top_k, frameworks=["empco"],
                                         include_amending=True))
        else:
            date = {"top1_dense_cosine": None, "hits": []}
        entries[f"{lang}|{text}"] = {"primary": pack(primary), "empco_date": date}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"note": f"retrieval dump; mode={cfg.mode}; primary include_amending={cfg.include_amending} "
                                       f"top_k={cfg.top_k}; empco_date: frameworks=[empco], include_amending=True, "
                                       f"top_k={cfg.date_pass_top_k}, only when date intent",
                               "entries": entries}, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(entries)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    from generation.cli import default_retriever
    from generation.config import GenConfig
    qs = [json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    n = dump(qs, default_retriever(), GenConfig(), Path(a.out))
    print(f"wrote {a.out} ({n} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
