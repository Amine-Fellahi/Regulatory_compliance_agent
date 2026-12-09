LOCAL MODEL RUN: small local model, PRELIMINARY: these numbers are not a statement about answer quality of any production model. LOCAL PROFILE (top_k 3, context ~3500 tokens). PRELIMINARY: draft questions, n=20.

# Answer evaluation summary, run 20261209T192233Z

- client: ollama (model id qwen2:7b); questions: `evaluation/questions/smoke_v1.draft.jsonl` (sha256 d08f4e938f17); n=20
- index manifest sha256 4c7d1e1e44a5; system prompt sha256 c2b16c3c4b4a
- gate floor {'EN': 0.45, 'FR': 0.45} calibrated=False (placeholder unless True)

## Headline

- clean answers (no failed check): 5% (1/20)
- refusal rate: 20% (4/20); false-refusal (in-scope refused): 22% (4/18); false-accept (out-of-scope answered): 100% (2/2)
- abstention split: {'gate': 0, 'llm': 4}; runtime status counts: {'abstained': 4, 'unverified': 14, 'verified': 2}
- EN/FR pair agreement (both twins clean): 0/10 pairs (one twin only: 1, neither: 9)
- cost/usage: $0.0000 (local model), input 52699 tok, output 6645 tok, cache reads 0 tok, cache hits 0, served models ['qwen2:7b']

## Per-check pass rate (applicable records only)

| check | severity | pass |
|---|---|---|
| schema | fail | 100% (20/20) |
| has_citations | fail | 100% (16/16) |
| citation_ids | fail | 44% (7/16) |
| context_membership | fail | 75% (12/16) |
| quotes_verbatim | fail | 19% (3/16) |
| abstain_has_no_citations | fail | 100% (4/4) |
| empco_rule | fail | 81% (13/16) |
| abstention | fail | 70% (14/20) |
| required_facts | fail | 93% (13/14) |
| required_gold | fail | 71% (10/14) |
| disclaimer | fail | 100% (20/20) |
| amending_or_recital_only | warn | 81% (13/16) |
| language | warn | 100% (16/16) |
| language_field | warn | 90% (18/20) |
| runtime_verified | metric | 30% (6/20) |

## By category

| group | n | clean | abstained |
|---|---|---|---|
| empco_direct | 2 | 50% (1/2) | 0% (0/2) |
| empco_via_ucpd | 4 | 0% (0/4) | 25% (1/4) |
| out_of_scope | 2 | 0% (0/2) | 0% (0/2) |
| ppwr | 10 | 0% (0/10) | 30% (3/10) |
| ucpd | 2 | 0% (0/2) | 0% (0/2) |

## By language

| group | n | clean | abstained |
|---|---|---|---|
| EN | 10 | 10% (1/10) | 0% (0/10) |
| FR | 10 | 0% (0/10) | 40% (4/10) |

## Per question

| question | lang | category | status | failed | warned |
|---|---|---|---|---|---|
| q001 | EN | ppwr | verified | required_gold | - |
| q002 | FR | ppwr | unverified | citation_ids, context_membership, quotes_verbatim | - |
| q003 | EN | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q004 | FR | ppwr | abstained | abstention | language_field |
| q005 | EN | ppwr | unverified | quotes_verbatim | - |
| q006 | FR | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q007 | EN | ppwr | unverified | citation_ids, quotes_verbatim, required_facts | - |
| q008 | FR | ppwr | abstained | abstention | - |
| q009 | EN | ucpd | unverified | citation_ids, context_membership, quotes_verbatim | - |
| q010 | FR | ucpd | unverified | quotes_verbatim | - |
| q011 | EN | out_of_scope | unverified | abstention, quotes_verbatim | amending_or_recital_only |
| q012 | FR | out_of_scope | unverified | abstention, citation_ids | - |
| q013 | EN | empco_direct | verified | - | - |
| q014 | FR | empco_direct | unverified | citation_ids, context_membership, quotes_verbatim | - |
| q015 | EN | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q016 | FR | ppwr | abstained | abstention | language_field |
| q017 | EN | empco_via_ucpd | unverified | empco_rule, quotes_verbatim, required_gold | amending_or_recital_only |
| q018 | FR | empco_via_ucpd | abstained | abstention | - |
| q019 | EN | empco_via_ucpd | unverified | empco_rule, quotes_verbatim, required_gold | amending_or_recital_only |
| q020 | FR | empco_via_ucpd | unverified | citation_ids, context_membership, empco_rule, quotes_verbatim, required_gold | - |

All rates are descriptive (small n). Nothing here is a significance claim.
