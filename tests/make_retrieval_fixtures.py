"""Create tests/fixtures/retrieval_fixtures.json from the REAL Retriever (loads the local embedding model, no API).

    PYTHONPATH=. .venv-retrieval/bin/python tests/make_retrieval_fixtures.py

Saves both retrieval passes (primary: hybrid / no amending / top 5, and the EmpCo date pass) per question.
Hit text is dropped (context is rebuilt from data/chunks).
"""
import json
from pathlib import Path

from generation.cli import default_retriever

ROOT = Path(__file__).resolve().parents[1]
QS = ROOT / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
WANT = {"q009", "q010", "q004", "q011", "q013", "q014"}
EXTRA = [("EN", "What is the capital of Australia?"), ("EN", "How do I bake sourdough bread at home?")]


def pack(r):
    return {"top1_dense_cosine": r.top1_dense_cosine,
            "hits": [{"rank": h.rank, "parent_id": h.parent_id, "chunk_id": h.chunk_id, "framework": h.framework,
                      "lang": h.lang, "score": h.score, "dense_cosine": h.dense_cosine, "is_amending": h.is_amending,
                      "amends": h.amends, "n_chunks_matched": h.n_chunks_matched} for h in r.hits]}


def main():
    R = default_retriever()
    items = [(q["lang"], q["question"]) for q in map(json.loads, QS.read_text().splitlines()) if q["qid"] in WANT]
    entries = {}
    for lang, q in items + EXTRA:
        entries[f"{lang}|{q}"] = {
            "primary": pack(R.search(q, lang, mode="hybrid", top_k=5, frameworks=None, include_amending=False)),
            "empco_date": pack(R.search(q, lang, mode="hybrid", top_k=2, frameworks=["empco"], include_amending=True)),
        }
    out = ROOT / "tests" / "fixtures" / "retrieval_fixtures.json"
    out.write_text(json.dumps({"note": "real Retriever output; mode=hybrid; primary include_amending=False top_k=5; "
                                       "empco_date: frameworks=[empco], include_amending=True, top_k=2",
                               "entries": entries}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, len(entries))


main()
