# generation/

Question -> route -> retrieve -> gate -> assemble context -> generate -> verify -> `AnswerResult`.

Status (honest): the layer has been run with `MockClient` (canned output) and, in Stage B2 (2026-12-09), live through a
real local Ollama server: llama3.2:latest and qwen2:7b, 5 of the 20 draft questions each (q009, q010, q011, q013, q017),
--local-profile, replayed retrieval fixture, LOCAL MODEL RUN / PRELIMINARY banners. 5 questions, descriptive only; the
pipeline is NOT validated, there is no accuracy claim, and the gate floor stays UNCALIBRATED. No full 20-question run yet. `AnthropicClient` exists but has never been executed (paid, lazy
import of `anthropic`). No key is handled by this code.

## Web UI (no LLM, no cost)

```
PYTHONPATH=. .venv-retrieval/bin/python -m generation.server [--port 8080]
```

Starts a local server on `127.0.0.1:8080` (loopback only). Open `http://127.0.0.1:8080` in your browser.
Loads BGE-M3 once; serves a single-page HTML UI (`generation/static/index.html`) where you can type a
question, choose EN/FR, and see ranked articles with scores, matched chunk text, and the disclaimer.
No new dependencies — stdlib `http.server` only.

## Retrieval-only CLI (no LLM, no cost)

```
PYTHONPATH=. .venv-retrieval/bin/python -m generation.retrieve "question" --lang EN|FR [--top-k 5] [--mode hybrid|dense]
    [--frameworks ucpd,empco,ppwr] [--include-amending] [--json] [--full-text] [--show-anyway] [--repl]
```

Prints per hit: rank, parent id, framework, article label, dense cosine, amending flag and the exact legal text
(matched chunk marked; truncated unless `--full-text`), then the code-owned disclaimer in the question's language.
Below the gate floor (0.45, UNCALIBRATED) it prints `NO CONFIDENT MATCH (...)` and hides hits unless `--show-anyway`.
EmpCo-theme questions list UCPD hits first (original ranks kept) with a note that EmpCo amends the UCPD; the date
second pass from `routing.py` is shown as its own section. `--repl` loads BGE-M3 once for many queries.

## Local model (Ollama), stage B1 only

`python -m generation.cli ask Q --lang EN --client ollama --ollama-model NAME [--num-ctx 4096] [--keep-alive 30s]
[--local-profile]` (`--dry-run` stays an alias of `--client mock`; `--budget-usd` is required only for `anthropic`).

- `OllamaClient` (llm.py): HTTP `POST /api/chat` (`stream:false`, `format` = answer schema, temperature 0, fixed seed,
  `num_ctx` 4096, `num_predict` 700 capped by the request, `keep_alive` 30s) and `GET /api/tags` for the model digest.
  Host from `OLLAMA_HOST`, default `127.0.0.1:11434`; non-loopback hosts are refused unless `allow_remote=True`.
  It never runs the `ollama` binary and never starts or pulls anything: if the server is down it fails with
  "start `ollama serve` yourself". Timeouts connect 3 s / read 300 s; one retry on connection error, none on timeout.
  `done_reason == "length"` raises `GenerationError` (truncated JSON).
- HTTP uses `requests` when it is importable, otherwise stdlib `urllib` (same behaviour). Neither is imported at module load.
- Cost: clients carry `zero_cost` (True for mock, replay, Ollama). `answer.py` books 0.0 for them, never touches the
  price table or `BudgetGuard`, and sets `AnswerResult.local` (also in the `generate` trace step).
- Cache: Ollama answers are cached on disk; the key now includes model digest, `num_ctx`, `num_predict`, temperature
  and seed (`cache.request_key(extra=...)`; keys without `extra` are unchanged). A cache check needs the server to
  report the digest; a cached answer is not served if the model file changed.
- `--local-profile`: `top_k` 3 and a ~3500-token context budget (`GenConfig.apply_local_profile`). Runs print and record
  when it was used.
- Tests use a stdlib fake Ollama (`tests/fake_ollama.py`, 127.0.0.1, ephemeral port).

## Run (no spend)

```
PYTHONPATH=. .venv-retrieval/bin/python -m generation.cli ask 'When is a commercial practice considered misleading?' --lang EN --dry-run
... --retrieval-fixture tests/fixtures/retrieval_fixtures.json   # replay saved retrieval, no model load
... --show-context --trace --json
PYTHONPATH=. .venv-retrieval/bin/python -m pytest tests -q --ignore=tests/test_retrieval_smoke.py
```

`--dry-run` uses `MockClient` (canned JSON citing the top-1 parent with a real verbatim quote), prints the exact
rendered prompt and an estimate (chars/4 tokens; typical and upper-bound output cost). Without `--dry-run` the CLI
requires `--budget-usd` (no default) and would call the live client; do not do that before stage 2 is approved.

## Files

config.py (all knobs, price table "cached 2026-11-03, re-check live"), routing.py (date-intent keyword router),
context.py (parent assembly, labelled blocks, 8k-token budget, annex rule), gate.py (pre-LLM floor on
top1_dense_cosine), prompts/system_v1.md (versioned, sha256 logged as prompt_hash), disclaimer.py (code-owned
EN/FR strings), schema.py (strict JSON schema + AnswerResult), llm.py (LLMClient, MockClient, ReplayClient,
AnthropicClient, OllamaClient, BudgetGuard), retrieve.py (retrieval-only CLI), cache.py (generation/cache/, key = model+effort+max_tokens+system hash+messages+schema),
checks.py (deterministic checks), answer.py, cli.py.

## Decisions implemented

Model claude-sonnet-5-5, effort medium, max_tokens 4000, no server-side fallbacks (response.model logged).
Retrieval hybrid / amending off / top_k 5, plus EmpCo date second pass (frameworks=[empco], amending on, top_k 2)
when the router fires (date keyword AND EmpCo cue). Annex rule: matched chunk + neighbouring chunk with point range,
whole annex when 2+ chunks matched. No repair retry: a failed citation check gives status `unverified` + warning.
Gate floors (EN 0.45, FR 0.45) are **UNCALIBRATED placeholders**.

## Stage 2 (answer checks and scoring on MOCK output; nothing paid)

Quote check tightened: a citation's quote must be a verbatim substring (NFKC, whitespace, quote-mark normalised) of
the text of the CITED CHUNK (`chunk_id`), not just of the parent; a quote that exists only in a sibling chunk fails.
`Context.chunk_texts()` supplies per-chunk text; `MockClient` cites the first chunk of the top block with a quote
from that chunk. `AnswerResult` gained `context_chunk_ids` and `model_language` so a stored run can be re-checked.
Gate floor stays the 0.45 placeholder (UNCALIBRATED; the two out-of-scope draft questions score about 0.54 and pass it).

```
PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_answers.py [QUESTIONS.jsonl]   # MockClient only
python3 evaluation/scripts/check_answers.py evaluation/runs/answers_<UTC>_mock.jsonl -v
python3 evaluation/scripts/score_answers.py evaluation/runs/answers_<UTC>_mock.jsonl
PYTHONPATH=. .venv-retrieval/bin/python -m pytest tests -q            # add --ignore=tests/test_retrieval_smoke.py to skip the slow test
```

`run_answers.py` accepts `--client mock` and `--client ollama --model NAME` (local; run live on 5 draft questions in Stage B2, descriptive only; `--qids q009,q010` runs a subset and the banner says so);
anything else exits with "not approved in stage 2". See evaluation/README.md, "Answer evaluation".

## .gitignore

Applied (owner-approved): `.venv-retrieval/`, `generation/cache/`, `generation/logs/`, `evaluation/runs/answers_*.jsonl`
(raw answer runs are not committed; commit summaries only).
