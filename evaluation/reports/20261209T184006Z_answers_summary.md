LOCAL MODEL RUN: small local model, PRELIMINARY: these numbers are not a statement about answer quality of any production model. LOCAL PROFILE (top_k 3, context ~3500 tokens). PRELIMINARY: draft questions, n=5.

# Answer evaluation summary, run 20261209T181937Z_a

- client: ollama (model id qwen2:7b); questions: `evaluation/questions/smoke_v1.draft.jsonl` (sha256 d08f4e938f17); n=5
- index manifest sha256 4c7d1e1e44a5; system prompt sha256 5aee57872c79
- gate floor {'EN': 0.45, 'FR': 0.45} calibrated=False (placeholder unless True)

## Headline

- clean answers (no failed check): 40% (2/5)
- refusal rate: 20% (1/5); false-refusal (in-scope refused): 0% (0/4); false-accept (out-of-scope answered): 0% (0/1)
- abstention split: {'gate': 0, 'llm': 1}; runtime status counts: {'unverified': 4, 'verified': 1}
- EN/FR pair agreement (both twins clean): 0/4 pairs (one twin only: 0, neither: 4)
- cost/usage: $0.0000 (local model), input 12883 tok, output 1744 tok, cache reads 0 tok, cache hits 0, served models ['qwen2:7b']

## Per-check pass rate (applicable records only)

| check | severity | pass |
|---|---|---|
| schema | fail | 100% (5/5) |
| has_citations | fail | 100% (4/4) |
| citation_ids | fail | 100% (4/4) |
| context_membership | fail | 100% (4/4) |
| quotes_verbatim | fail | 25% (1/4) |
| abstain_has_no_citations | fail | 100% (1/1) |
| empco_rule | fail | 75% (3/4) |
| abstention | fail | 100% (5/5) |
| required_facts | fail | 100% (4/4) |
| required_gold | fail | 75% (3/4) |
| disclaimer | fail | 100% (5/5) |
| amending_or_recital_only | warn | 75% (3/4) |
| language | warn | 100% (4/4) |
| language_field | warn | 100% (5/5) |
| runtime_verified | metric | 40% (2/5) |

## By category

| group | n | clean | abstained |
|---|---|---|---|
| empco_direct | 1 | 100% (1/1) | 0% (0/1) |
| empco_via_ucpd | 1 | 0% (0/1) | 0% (0/1) |
| out_of_scope | 1 | 100% (1/1) | 100% (1/1) |
| ucpd | 2 | 0% (0/2) | 0% (0/2) |

## By language

| group | n | clean | abstained |
|---|---|---|---|
| EN | 4 | 50% (2/4) | 25% (1/4) |
| FR | 1 | 0% (0/1) | 0% (0/1) |

## Per question

| question | lang | category | status | failed | warned |
|---|---|---|---|---|---|
| q009 | EN | ucpd | unverified | quotes_verbatim | - |
| q010 | FR | ucpd | unverified | quotes_verbatim | - |
| q011 | EN | out_of_scope | unverified | - | - |
| q013 | EN | empco_direct | verified | - | - |
| q017 | EN | empco_via_ucpd | unverified | empco_rule, quotes_verbatim, required_gold | amending_or_recital_only |

All rates are descriptive (small n). Nothing here is a significance claim.
