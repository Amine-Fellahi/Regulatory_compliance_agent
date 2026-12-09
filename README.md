# Regulatory compliance RAG (work in progress)

A retrieval-augmented question answering tool over three EU texts, in English and French:

- PPWR: Packaging and Packaging Waste Regulation
- UCPD: Unfair Commercial Practices Directive (consolidated text, which already includes the EmpCo amendments)
- EmpCo: Directive on empowering consumers for the green transition (amends the UCPD)

It returns exact legal text and, in the generation layer, grounded answers with citations. It gives general legal
information, not legal advice. **This project is not finished and none of its numbers are final.**

## Status

| Part | State |
|---|---|
| Ingestion, chunking, BGE-M3 index (PPWR, UCPD, EmpCo; EN and FR) | built |
| Retrieval (dense and hybrid BM25 + dense) | evaluated, PRELIMINARY (draft questions, n=20, 18 in scope) |
| Retrieval-only CLI (`python -m generation.retrieve`) | built; no LLM, no cost |
| Generation layer (route, gate, context, checks) | built and tested on `MockClient` only; NOT RUN LIVE |
| Ollama client (local model) | tested against a fake server, then run live once (Stage B2, 2026-12-09): llama3.2 and qwen2:7b, 5 draft questions each, descriptive only, NOT validated; full 20-question run (B3) not done |
| Anthropic client | exists, never executed |
| Gate floor (top-1 dense cosine 0.45) | UNCALIBRATED placeholder |
| Question set | draft (written by an agent, not yet owner-approved); n=20 |

No statement is made about the answer quality of any model. The answers report `20261209T133049Z` was produced
with `MockClient` (canned output): it tests the harness, not quality.

## Retrieval numbers (PRELIMINARY)

Source: `evaluation/reports/20261209T131014Z_summary.md`. 20 draft questions, 18 in scope, same-language retrieval,
frameworks not filtered. One question is 5.6 points; the intervals are wide.

| Metric | hybrid, amending excluded | dense, amending excluded |
|---|---|---|
| Hit@1 (strict) | 0.61 (11/18) | 0.72 (13/18) |
| Hit@5 (strict) | 1.00 (18/18) | 0.94 (17/18) |
| MRR (strict) | 0.74 | 0.79 |
| routing, top-1 framework as expected | 0.78 (14/18) | 0.78 (14/18) |
| EN Hit@5 / FR Hit@5 | 1.00 / 1.00 | 0.89 / 1.00 |
| parity_hit@5 (EN and FR twin both found) | 1.00 (9/9 pairs) | 0.89 (8/9) |

Scores may be inflated: the draft questions were written by an agent and are close to the article wording.

## Known weak spots

- Hybrid Hit@1 is only 0.61 (strict); the right article is usually in the top 5 but often not first.
- Routing to the expected framework is right for 14 of 18 questions (0.78).
- EmpCo amending leak: with amending texts included, an EmpCo amending parent outranks the first required hit for
  3 of 18 questions (0.17). The default configuration excludes amending parents (leak 0 by construction), and
  EmpCo-theme questions are answered from the UCPD, citing EmpCo only for what changed or for dates.
- `ucpd:annex:I` is a coarse parent: finding it does not show that the right point (for example 2a, 4c) was found.
- The two out-of-scope draft questions reach top-1 cosine about 0.54, above the 0.45 placeholder floor, so the gate
  would not stop them; a clearly unrelated question ("capital of Australia") scored about 0.31 and is stopped.
  The floor needs calibration on more questions.
- Only 2 out-of-scope questions and one pair per theme: no per-category claims.

## How to run

Retrieval and generation code run from the project root with the retrieval virtualenv (Python 3.13). BGE-M3 runs on
CPU and needs a few GB of RAM; run one process at a time.

```
# retrieval only, shows the exact legal text; no LLM, no cost
PYTHONPATH=. .venv-retrieval/bin/python -m generation.retrieve "When is a commercial practice misleading?" --lang EN
PYTHONPATH=. .venv-retrieval/bin/python -m generation.retrieve --lang FR --repl      # keeps the model loaded

# generation dry run with the canned MockClient (no network, no key)
PYTHONPATH=. .venv-retrieval/bin/python -m generation.cli ask "..." --lang EN --dry-run

# offline test suite
PYTHONPATH=. .venv-retrieval/bin/python -m pytest tests -q --ignore=tests/test_retrieval_smoke.py
```

A local model through Ollama (`--client ollama --ollama-model NAME`) needs a server you start yourself; the code never
starts it, never pulls models and only talks to loopback. It has only been tested against a fake server.
See `generation/README.md` and `evaluation/README.md`.

## Layout

- `config/frameworks.yaml`: which texts are in scope
- `ingestion/`: download, parse, chunk
- `data/`: raw, parsed, chunks, and the BGE-M3 index
- `retrieval/`: embedders, index build, dense and hybrid search
- `generation/`: retrieval CLI, routing, gate, context assembly, LLM clients, checks, answer pipeline
- `evaluation/`: question schema, draft questions, scoring scripts, reports, run outputs
- `tests/`: offline tests (fixtures replace the model; a fake Ollama server replaces a real one)

## Reports

- Retrieval (PRELIMINARY): `evaluation/reports/20261209T131014Z_summary.md` (and `.json`)
- Answer harness on MockClient (not quality): `evaluation/reports/20261209T133049Z_answers_summary.md`
