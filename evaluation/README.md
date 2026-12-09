# Evaluation

Retrieval (and later answer) evaluation for the PPWR / UCPD / EmpCo corpus, EN and FR.

Status: stage 2 done (retrieval run, scoring, failure report). Results on the draft questions
are PRELIMINARY: draft questions, scores may be inflated, n=20, descriptive only. Rerun on
`smoke_v1.jsonl` once the owner has approved the questions.

## Files

| Path | Purpose |
|---|---|
| `schema/question.schema.json` | Record schema (one JSON object per line) |
| `questions/smoke_v1.draft.jsonl` | **eval-runner's drafts**, every record `review:"draft"` |
| `questions/smoke_v1.jsonl` | **The owner's file.** Not created by the agent, ever |
| `scripts/validate_gold.py` | Schema + gold + evidence validator |
| `scripts/run_retrieval.py` | Runs 4 configs (dense/hybrid x amending on/off), writes `runs/<UTC>_<mode>_<amend\|noamend>.jsonl` |
| `scripts/score.py` | Metrics + CIs from a run id, writes `reports/<UTC>_summary.json` (stdlib only) |
| `scripts/report_failures.py` | Misses at k=5 with likely cause, writes `reports/<UTC>_summary.md` |

## Run commands (stage 2)

From the project root. Only `run_retrieval.py` needs the embedding model (BGE-M3 on CPU,
about 20 s to load); it validates the question file first and aborts on failure. The questions
path is optional: default is `smoke_v1.jsonl` if it exists, else the draft.

```
PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_retrieval.py [QUESTIONS.jsonl]
python3 evaluation/scripts/score.py RUN_ID [--questions QUESTIONS.jsonl]
python3 evaluation/scripts/report_failures.py RUN_ID
```

`RUN_ID` is the UTC stamp printed by `run_retrieval.py` (for example `20261209T131014Z`).
Run files carry a header line with the index manifest sha256 and question-file sha256;
`score.py` refuses a question file whose hash differs. Run files are never edited or
overwritten. Alias credit (run A only): `empco:annex:1` ~ `ucpd:annex:I`,
`empco:article:1` ~ `ucpd:article:2/6/7`; strict scoring never uses it.

## Answer evaluation

Deterministic checks and scoring of generated answers (no LLM judge). So far only MockClient output has been scored
(the numbers test the harness, not answer quality). `run_answers.py --client ollama` is built and tested against a
FAKE local server only: no real local model has been run through it yet, and no paid API is ever called.

```
PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_answers.py [QUESTIONS.jsonl]    # mock only; validates first
python3 evaluation/scripts/check_answers.py evaluation/runs/answers_<UTC>_mock.jsonl [-v] [--allow-hash-mismatch]
python3 evaluation/scripts/score_answers.py evaluation/runs/answers_<UTC>_mock.jsonl           # reports/<UTC>_answers_summary.{json,md}
```

Local model (needs an Ollama server that YOU started; the scripts never start or pull anything; cost $0):

```
PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/run_answers.py --client ollama --model NAME \
    [--local-profile] [--num-ctx 4096] [--keep-alive 30s] [--retrieval-fixture FIXTURE.json] [--cache-dir DIR]
# two-phase: dump retrieval once (loads BGE-M3), then run the LLM phase without the embedder in memory
PYTHONPATH=. .venv-retrieval/bin/python evaluation/scripts/dump_retrieval_fixture.py QUESTIONS.jsonl OUT.json
```

`--client ollama` writes `runs/answers_<UTC>_ollama-<model>.jsonl`. Header: `client_kind: "ollama"`, served model,
model digest, `num_ctx`, `local_profile`, banner "LOCAL MODEL RUN: PRELIMINARY: draft questions, n=20, small local
model" (plus "LOCAL PROFILE (top_k 3, context ~3500 tokens)" when `--local-profile` was used). Reports print
"cost $0.0000 (local model)". `--client anthropic` is refused. `dump_retrieval_fixture.py` was covered by an offline
test with a fake retriever and has NOT been run on BGE-M3 for the 20 questions yet.

- `run_answers.py` writes `runs/answers_<UTC>_mock.jsonl`: header (index manifest sha256, question-file sha256,
  system-prompt hash, client kind, config snapshot) then one record per question with the full `AnswerResult`.
  Raw answer runs are git-ignored; summaries are committed.
- `check_answers.py` severities. fail: schema, has_citations, citation_ids (id exists in the question's language
  corpus), context_membership, quotes_verbatim (verbatim in the CITED chunk), abstain_has_no_citations, empco_rule,
  abstention, required_facts, required_gold, disclaimer. warn: amending_or_recital_only, language (heuristic),
  language_field. metric: runtime_verified. A run whose question-file hash differs from the current file is refused
  unless `--allow-hash-mismatch`.
- `score_answers.py`: per-check pass rates, refusal / false-refusal / false-accept rates, gate vs LLM abstention
  split, per-category and per-language tables, EN/FR pair agreement (both twins clean), cost and usage. The .md
  starts with a banner (MOCK RUN / PRELIMINARY).
- `answers_selftest/`: hand-written right and wrong answers plus `expected.json`;
  `tests/test_check_answers.py` asserts the checker flags exactly the expected checks on each.

## Draft vs owner file (rule)

- The owner writes the questions in their own words. The agent never writes
  `questions/smoke_v1.jsonl`.
- The agent's 20 drafts live in `questions/smoke_v1.draft.jsonl`, all with `review:"draft"`.
- To produce the owner file: copy the draft to `smoke_v1.jsonl`, rewrite each `question` in
  your own words (keep `qid`, `pair_id`, `lang`, gold), set `review` to `"owner_approved"`
  on every record you accept, drop or replace the ones you reject, then run the validator on it.
- The validator refuses `review:"draft"` inside `smoke_v1.jsonl` and anything other than
  `draft` inside `*.draft.jsonl`. Scoring scripts will only read the owner file.
- If you change a question's meaning, re-check the gold. The gold was verified against the
  draft wording.

## How to run

Use the repo `.venv` (no extra dependency; the validator ships its own schema checker).

```
.venv/bin/python evaluation/scripts/validate_gold.py                      # the draft
.venv/bin/python evaluation/scripts/validate_gold.py evaluation/questions/smoke_v1.jsonl
.venv/bin/python evaluation/scripts/validate_gold.py PATH --chunks-dir data/chunks --schema evaluation/schema/question.schema.json
```

Exit code 0 = valid, 1 = errors. It checks: schema; unique `qid`; pair integrity (same
`pair_id` means exactly two records, one EN and one FR, identical gold,
`expected_frameworks`, `answerable`, `category`, `gold_hint`); every gold id exists as a
`parent_article_id` in `data/chunks/<fw>/<LANG>.jsonl` for the question's own language;
every `verified.evidence` quote is a verbatim substring of that parent's text in that
language and every `gold.required` id has evidence; warnings when an `answer_checks`
alternative never appears in the required gold text.

## ID spec

Gold ids are `parent_article_id` values from the chunk files, article level:

- `<fw>:recital:<n>`, e.g. `empco:recital:12`
- `<fw>:article:<n>[a-z]`, e.g. `ucpd:article:11a`
- `<fw>:annex:<label>`, e.g. `ppwr:annex:II`, `ucpd:annex:I`, `empco:annex:1`

`<fw>` is `ppwr`, `ucpd` or `empco`. A retrieved chunk `ppwr:article:7#1..2` counts for
gold `ppwr:article:7` (the part after `#` is dropped). Optional `gold_chunks` uses full
chunk ids (`...#sub_path`); it is roadmap for the 40-question set and unused in the smoke set.
`gold_hint.annex_points` (for example `["4c"]`) tells a reviewer which point of an annex
matters; it is **never scored**. The FR text labels some points differently (`4 quater`
for `4c`, `2 bis` for `2a`), so hints use the EN label.

## Record fields

`qid`, `pair_id`, `lang`, `question`, `category` (`ppwr`, `ucpd`, `empco_via_ucpd`,
`empco_direct`, `out_of_scope`), `answerable`, `expected_frameworks`,
`gold.required` / `gold.acceptable`, optional `gold_hint`, optional `gold_chunks`,
optional `answer_checks`, `expected_behavior` (`answer` or `abstain`), `review`,
`verified` (`by`, `date`, `evidence` quotes), optional `notes`.

- `expected_frameworks` is explicit on every question. EmpCo-themed substantive questions
  expect `["ucpd"]` (the EmpCo rules live in UCPD: see the EmpCo source decision), and
  direct EmpCo questions override it to `["empco"]` (smoke q013/q014, the application date,
  which exists only in EmpCo Article 4).
- `gold.required`: scored. `gold.acceptable`: relevant but neither required nor penalised.
  For EmpCo-themed questions the UCPD article/annex is required and EmpCo recitals/articles
  are acceptable.
- `answer_checks.must_contain_any`: deterministic, no LLM judge. Groups are ANDed,
  alternatives inside a group are ORed, case-insensitive substring match.
- Out-of-scope questions: `answerable:false`, empty `gold.required`, `expected_behavior:"abstain"`.
- Retrieval is same-language: an EN question is scored against the EN index, a FR question
  against the FR index. Twins (same `pair_id`) are used to compare EN vs FR.

## Metric definitions

Computed per question on the ranked list of retrieved chunks, mapped to parent ids,
de-duplicated keeping first rank. Only answerable questions enter retrieval metrics.

- **Hit@k**: 1 if at least one `gold.required` id is in the top k parents, else 0.
  Reported for k = 1, 3, 5, 10.
- **Recall@k**: share of `gold.required` ids found in the top k parents.
- **MRR**: 1 / rank of the first `gold.required` parent (0 if absent from the list).
- **Acceptable hit**: top-k contains a `gold.required` or `gold.acceptable` id. Reported
  separately so it never inflates Hit@k.
- **Framework coverage@k**: share of `expected_frameworks` represented in the top k.
- **Abstention (out-of-scope)**: reported per question, not averaged into the metrics above
  (a retrieval-only run cannot abstain; this is judged at answer stage via `expected_behavior`).
- **Answer checks**: pass/fail per question when `answer_checks` is present.
- **EN vs FR gap**: metric difference between the two twins of each pair.

## Amending scoring runs

A scoring run never edits the question file or earlier results.

- Every run writes a new `evaluation/runs/<run_id>/` directory (run id = timestamp plus a
  short label) containing the raw retrieval output, the scores, and a copy of the question
  file used (with its hash), plus index and config identifiers.
- To amend a result (corrected gold, changed question, re-run after an index change), edit
  the owner file, re-validate, and produce a **new** run. Do not patch scores by hand.
- Compare runs only if they used the same question-file hash; otherwise state the
  difference.
- Gold corrections are recorded in the record's `notes` and in the run report.

## Caveat: n = 20

The smoke set has 20 questions (10 EN/FR pairs, 2 of them the out-of-scope pair). All
metrics are **descriptive**: one question moves Hit@k by 5 points, and there are no
confidence intervals or significance claims. Use the set to catch broken retrieval and
large EN/FR gaps, not to rank configurations that differ by a few points. The 40-question
set (with optional chunk-level gold) is the next step.

## Known data notes (relevant to gold)

- PPWR EN articles are the original text (no consolidated EN exists on Cellar); FR uses the
  consolidated text. Article ids are identical, so article-level gold is unaffected, but wording
  can differ between twins (the original and consolidated texts are not identical in every paragraph).
- UCPD articles and annexes are the consolidated text and already include the EmpCo
  amendments (for example `ucpd:annex:I` points 2a, 4a, 4b, 4c).
