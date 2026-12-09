LOCAL MODEL RUN: small local model, PRELIMINARY: these numbers are not a statement about answer quality of any production model. LOCAL PROFILE (top_k 3, context ~3500 tokens). PRELIMINARY: draft questions, n=5.

# Answer evaluation summary, run 20261209T181937Z_a

- client: ollama (model id llama3.2); questions: `evaluation/questions/smoke_v1.draft.jsonl` (sha256 d08f4e938f17); n=5
- index manifest sha256 4c7d1e1e44a5; system prompt sha256 5aee57872c79
- gate floor {'EN': 0.45, 'FR': 0.45} calibrated=False (placeholder unless True)

## Headline

- clean answers (no failed check): 0% (0/5)
- refusal rate: 0% (0/5); false-refusal (in-scope refused): 0% (0/4); false-accept (out-of-scope answered): 100% (1/1)
- abstention split: {'gate': 0, 'llm': 0}; runtime status counts: {'unverified': 4, 'verified': 1}
- EN/FR pair agreement (both twins clean): 0/4 pairs (one twin only: 0, neither: 4)
- cost/usage: $0.0000 (local model), input 12759 tok, output 1262 tok, cache reads 0 tok, cache hits 0, served models ['llama3.2']

## Per-check pass rate (applicable records only)

| check | severity | pass |
|---|---|---|
| schema | fail | 100% (5/5) |
| has_citations | fail | 100% (5/5) |
| citation_ids | fail | 20% (1/5) |
| context_membership | fail | 60% (3/5) |
| quotes_verbatim | fail | 40% (2/5) |
| abstain_has_no_citations | fail | n/a |
| empco_rule | fail | 100% (5/5) |
| abstention | fail | 80% (4/5) |
| required_facts | fail | 0% (0/4) |
| required_gold | fail | 100% (4/4) |
| disclaimer | fail | 100% (5/5) |
| amending_or_recital_only | warn | 100% (5/5) |
| language | warn | 100% (5/5) |
| language_field | warn | 100% (5/5) |
| runtime_verified | metric | 20% (1/5) |

## By category

| group | n | clean | abstained |
|---|---|---|---|
| empco_direct | 1 | 0% (0/1) | 0% (0/1) |
| empco_via_ucpd | 1 | 0% (0/1) | 0% (0/1) |
| out_of_scope | 1 | 0% (0/1) | 0% (0/1) |
| ucpd | 2 | 0% (0/2) | 0% (0/2) |

## By language

| group | n | clean | abstained |
|---|---|---|---|
| EN | 4 | 0% (0/4) | 0% (0/4) |
| FR | 1 | 0% (0/1) | 0% (0/1) |

## Per question

| question | lang | category | status | failed | warned |
|---|---|---|---|---|---|
| q009 | EN | ucpd | unverified | citation_ids, context_membership, quotes_verbatim, required_facts | - |
| q010 | FR | ucpd | unverified | citation_ids, context_membership, quotes_verbatim, required_facts | - |
| q011 | EN | out_of_scope | unverified | abstention, citation_ids, quotes_verbatim | - |
| q013 | EN | empco_direct | verified | required_facts | - |
| q017 | EN | empco_via_ucpd | unverified | citation_ids, required_facts | - |

All rates are descriptive (small n). Nothing here is a significance claim.
