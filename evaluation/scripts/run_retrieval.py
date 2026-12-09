#!/usr/bin/env python3
"""Run retrieval for every question under 4 configs and store raw rankings.

PRELIMINARY when run on the draft questions (n=20, descriptive only).

Run from project root with the retrieval venv (needs the embedding model, CPU):
    PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_retrieval.py \
        [QUESTIONS_PATH] [--k-max 10] [--run-id UTC]

QUESTIONS_PATH defaults to evaluation/questions/smoke_v1.jsonl if it exists, else the draft.
Validates the file first (abort on failure). Writes
    evaluation/runs/<UTC>_<mode>_<amending>.jsonl   (4 files; never edited afterwards)
Line 1 of each file is a header record (index manifest sha256, question-file sha256, config);
then one record per question. No LLM, no network use beyond loading the local model.
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q_OWNER = ROOT / "evaluation" / "questions" / "smoke_v1.jsonl"
Q_DRAFT = ROOT / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
RUNS = ROOT / "evaluation" / "runs"
IDX = ROOT / "data" / "index" / "bge-m3"
K_MAX = 10


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="?", default=None)
    ap.add_argument("--k-max", type=int, default=K_MAX)
    ap.add_argument("--run-id", default=None, help="UTC stamp; default now")
    a = ap.parse_args()

    qpath = Path(a.questions) if a.questions else (Q_OWNER if Q_OWNER.exists() else Q_DRAFT)
    qpath = qpath.resolve()
    prelim = qpath.name.endswith(".draft.jsonl")
    v = subprocess.run([sys.executable, str(ROOT / "evaluation/scripts/validate_gold.py"), str(qpath)],
                       capture_output=True, text=True)
    print(v.stdout.strip())
    if v.returncode != 0:
        print(v.stderr)
        print("ABORT: validate_gold.py failed")
        return 1

    qs = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest_sha = sha256(IDX / "manifest.json")
    manifest = json.loads((IDX / "manifest.json").read_text())

    from retrieval.embedders import BGEM3Embedder
    from retrieval.search import Retriever
    emb = BGEM3Embedder(device="cpu", revision=manifest["embedder"]["revision"])
    R = Retriever(emb)

    run_id = a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RUNS.mkdir(parents=True, exist_ok=True)
    qsha = sha256(qpath)
    for mode in ("dense", "hybrid"):
        for inc in (True, False):
            tag = "amend" if inc else "noamend"
            out = RUNS / f"{run_id}_{mode}_{tag}.jsonl"
            if out.exists():
                print(f"ABORT: {out} exists (runs are never overwritten)")
                return 1
            header = {"type": "header", "run_id": run_id, "mode": mode, "include_amending": inc,
                      "frameworks": None, "collapse": True, "k_max": a.k_max,
                      "questions_path": str(qpath.relative_to(ROOT)), "questions_sha256": qsha,
                      "n_questions": len(qs), "preliminary": prelim,
                      "banner": ("PRELIMINARY: draft questions, scores may be inflated, n=20, descriptive only"
                                 if prelim else None),
                      "index_dir": str(IDX.relative_to(ROOT)), "index_manifest_sha256": manifest_sha,
                      "index_built_at_utc": manifest.get("built_at_utc"),
                      "embedder": manifest.get("embedder")}
            lines = [json.dumps(header, ensure_ascii=False)]
            for q in qs:
                r = R.search(q["question"], q["lang"], mode=mode, top_k=a.k_max, frameworks=None,
                             include_amending=inc, collapse=True)
                lines.append(json.dumps({
                    "type": "result", "qid": q["qid"], "pair_id": q["pair_id"], "lang": q["lang"],
                    "mode": mode, "include_amending": inc,
                    "top1_dense_cosine": r.top1_dense_cosine,
                    "hits": [{"rank": h.rank, "parent_id": h.parent_id, "chunk_id": h.chunk_id,
                              "framework": h.framework, "score": h.score, "dense_cosine": h.dense_cosine,
                              "is_amending": h.is_amending, "amends": h.amends,
                              "n_chunks_matched": h.n_chunks_matched} for h in r.hits]},
                    ensure_ascii=False))
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"wrote {out.relative_to(ROOT)} ({len(qs)} questions)")
    print(f"run_id={run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
