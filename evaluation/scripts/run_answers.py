#!/usr/bin/env python3
"""Run generation.answer() over a questions file and store the raw AnswerResults (MockClient, or a LOCAL Ollama model).

    PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_answers.py [QUESTIONS.jsonl] [--client mock]
        [--run-id UTC] [--retrieval-fixture PATH] [--local-profile]
    ... --client ollama --model NAME [--num-ctx 4096] [--keep-alive 30s]   # needs a running local Ollama server

--retrieval-fixture PATH replays saved retrieval ({"entries": {"<lang>|<question>": {"primary", "empco_date"}}},
written by evaluation/scripts/dump_retrieval_fixture.py) so no embedding model is loaded.
The ollama code path has only been tested against a FAKE local server; no real model has been run through it.

QUESTIONS defaults to evaluation/questions/smoke_v1.jsonl if it exists, else the draft (labelled draft in the
header). The file is validated with validate_gold.py first (abort on failure). Needs the retriever (retrieval venv,
loads BGE-M3 on CPU). Config: generation.config.GenConfig defaults (hybrid, include_amending False, top_k 5,
EmpCo date pass, gate floor 0.45 UNCALIBRATED).

Writes evaluation/runs/answers_<UTC>_mock.jsonl, or answers_<UTC>_ollama-<model>.jsonl (never overwritten): line 1 header (index manifest sha256,
question-file sha256, system-prompt hash, model/client kind, config snapshot), then one record per question:
{type:answer, qid, pair_id, lang, category, question, result: <full AnswerResult dict>}.
--client anthropic is refused. This script never imports anthropic.
"""
import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
Q_OWNER = ROOT / "evaluation" / "questions" / "smoke_v1.jsonl"
Q_DRAFT = ROOT / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
IDX = ROOT / "data" / "index" / "bge-m3"
BANNER_DRAFT = "PRELIMINARY: draft questions, n=20"
BANNER_LOCAL = "LOCAL MODEL RUN: PRELIMINARY: draft questions, n=20, small local model"
BANNER_MOCK = "MOCK RUN: answers are canned by MockClient, so results test the harness, NOT answer quality"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="?", default=None)
    ap.add_argument("--client", default="mock")
    ap.add_argument("--model", default=None, help="Ollama model name (with --client ollama)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--keep-alive", default="30s")
    ap.add_argument("--local-profile", action="store_true", help="top_k 3, context budget ~3500 tokens")
    ap.add_argument("--retrieval-fixture", default=None)
    ap.add_argument("--cache-dir", default=None, help="Ollama answer cache directory (default generation/cache)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--qids", default=None, help="comma-separated question ids to run (subset run, e.g. q009,q010)")
    a = ap.parse_args(argv)
    if a.client not in ("mock", "ollama"):
        print(f"error: --client {a.client!r} is not approved in stage 2 (only mock and local ollama are allowed). No paid client is run.")
        return 2
    if a.client == "ollama" and not a.model:
        print("error: --client ollama requires --model NAME")
        return 2

    qpath = (Path(a.questions) if a.questions else (Q_OWNER if Q_OWNER.exists() else Q_DRAFT)).resolve()
    draft = qpath.name.endswith(".draft.jsonl")
    v = subprocess.run([sys.executable, str(ROOT / "evaluation/scripts/validate_gold.py"), str(qpath)],
                       capture_output=True, text=True)
    print(v.stdout.strip())
    if v.returncode != 0:
        print(v.stderr)
        print("ABORT: validate_gold.py failed")
        return 1
    qs = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.qids:
        want = [x.strip() for x in a.qids.split(",") if x.strip()]
        unknown = set(want) - {q["qid"] for q in qs}
        if unknown:
            print(f"error: unknown qids {sorted(unknown)}")
            return 2
        qs = [q for q in qs if q["qid"] in want]

    from generation.answer import answer, load_system_prompt
    from generation.cli import default_retriever
    from generation.config import GenConfig, PRICE_TABLE_SOURCE
    from generation.llm import MockClient, OllamaClient

    cfg = GenConfig()
    if a.local_profile:
        cfg.apply_local_profile()
    if a.client == "ollama":
        cfg.model = a.model
        try:
            client = OllamaClient(a.model, num_ctx=a.num_ctx, keep_alive=a.keep_alive)
        except ValueError as e:
            print(f"error: {e}")
            return 2
        cfg.use_cache = True          # disk cache is keyed on model digest + options
        if a.cache_dir:
            cfg.cache_dir = Path(a.cache_dir)
    else:
        cfg.use_cache = False
        client = MockClient()
    _, prompt_hash = load_system_prompt(cfg)
    run_id = a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = "mock" if a.client == "mock" else "ollama-" + "".join(c if c.isalnum() or c in ".-" else "-" for c in a.model)
    out = cfg.runs_dir / f"answers_{run_id}_{tag}.jsonl"
    if out.exists():
        print(f"ABORT: {out} exists (runs are never overwritten)")
        return 1
    snap = {k: (str(v) if isinstance(v, Path) else v) for k, v in dataclasses.asdict(cfg).items()}
    if a.client == "mock":
        banner, served, digest = BANNER_MOCK, "mock", None
    else:
        banner, served, digest = BANNER_LOCAL, None, None
    if a.qids:
        banner += f". SUBSET RUN: {len(qs)} of the draft questions ({a.qids}), NOT the full n=20"
    if a.local_profile:
        banner += ". LOCAL PROFILE (top_k 3, context ~3500 tokens)"
    header = {"type": "header", "run_id": run_id, "client_kind": a.client, "model_id": cfg.model,
              "served_model": served, "model_digest": digest, "num_ctx": a.num_ctx if a.client == "ollama" else None,
              "local_profile": a.local_profile, "retrieval_fixture": a.retrieval_fixture,
              "cost_note": "cost $0.0000 (local model)" if a.client == "ollama" else None,
              "questions_path": str(qpath.relative_to(ROOT)),
              "questions_sha256": sha256(qpath), "n_questions": len(qs), "preliminary": draft,
              "banner": (banner + ". " + BANNER_DRAFT) if (draft and a.client == "mock") else banner,
              "index_dir": str(IDX.relative_to(ROOT)), "index_manifest_sha256": sha256(IDX / "manifest.json"),
              "system_prompt_path": str(cfg.system_prompt_path.relative_to(ROOT)),
              "system_prompt_sha256": prompt_hash,
              "price_table_source": PRICE_TABLE_SOURCE, "config": snap,
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}

    if a.retrieval_fixture:
        from generation.answer import FixtureRetriever
        retriever = FixtureRetriever(a.retrieval_fixture)
    else:
        retriever = default_retriever()
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(header, ensure_ascii=False)]
    for q in qs:
        res = answer(q["question"], q["lang"], config=cfg, client=client, retriever=retriever,
                     answer_checks=q.get("answer_checks"), gold_required=q["gold"]["required"],
                     expected_behavior=q["expected_behavior"])
        lines.append(json.dumps({"type": "answer", "qid": q["qid"], "pair_id": q["pair_id"], "lang": q["lang"],
                                 "category": q["category"], "question": q["question"], "result": res.to_dict()},
                                ensure_ascii=False))
        print(f"{q['qid']} {q['lang']} {q['category']:<15} status={res.status} abstained_by={res.abstained_by}")
    if a.client == "ollama":
        header["served_model"] = client.served_model
        header["model_digest"] = client.digest
        lines[0] = json.dumps(header, ensure_ascii=False)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}  ({'DRAFT questions, ' if draft else ''}{a.client.upper()} client)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
