LOCAL MODEL RUN: small local model, PRELIMINARY: these numbers are not a statement about answer quality of any production model. LOCAL PROFILE (top_k 3, context ~3500 tokens). PRELIMINARY: draft questions, n=20.

# Answer evaluation summary, run 20261209T185633Z_b3

- client: ollama (model id llama3.2); questions: `evaluation/questions/smoke_v1.draft.jsonl` (sha256 d08f4e938f17); n=20
- index manifest sha256 4c7d1e1e44a5; system prompt sha256 c2b16c3c4b4a
- gate floor {'EN': 0.45, 'FR': 0.45} calibrated=False (placeholder unless True)

## Headline

- clean answers (no failed check): 10% (2/20)
- refusal rate: 0% (0/20); false-refusal (in-scope refused): 0% (0/18); false-accept (out-of-scope answered): 100% (2/2)
- abstention split: {'gate': 0, 'llm': 0}; runtime status counts: {'error': 2, 'unverified': 16, 'verified': 2}
- EN/FR pair agreement (both twins clean): 0/10 pairs (one twin only: 2, neither: 8)
- cost/usage: $0.0000 (local model), input 46349 tok, output 4834 tok, cache reads 0 tok, cache hits 0, served models ['llama3.2']

## Per-check pass rate (applicable records only)

| check | severity | pass |
|---|---|---|
| schema | fail | 90% (18/20) |
| has_citations | fail | 89% (16/18) |
| citation_ids | fail | 39% (7/18) |
| context_membership | fail | 72% (13/18) |
| quotes_verbatim | fail | 33% (6/18) |
| abstain_has_no_citations | fail | n/a |
| empco_rule | fail | 83% (15/18) |
| abstention | fail | 89% (16/18) |
| required_facts | fail | 56% (9/16) |
| required_gold | fail | 50% (8/16) |
| disclaimer | fail | 100% (18/18) |
| amending_or_recital_only | warn | 89% (16/18) |
| language | warn | 100% (18/18) |
| language_field | warn | 89% (16/18) |
| runtime_verified | metric | 11% (2/18) |

## By category

| group | n | clean | abstained |
|---|---|---|---|
| empco_direct | 2 | 50% (1/2) | 0% (0/2) |
| empco_via_ucpd | 4 | 0% (0/4) | 0% (0/4) |
| out_of_scope | 2 | 0% (0/2) | 0% (0/2) |
| ppwr | 10 | 10% (1/10) | 0% (0/10) |
| ucpd | 2 | 0% (0/2) | 0% (0/2) |

## By language

| group | n | clean | abstained |
|---|---|---|---|
| EN | 10 | 10% (1/10) | 0% (0/10) |
| FR | 10 | 10% (1/10) | 0% (0/10) |

## Per question

| question | lang | category | status | failed | warned |
|---|---|---|---|---|---|
| q001 | EN | ppwr | unverified | citation_ids, context_membership, required_gold | - |
| q002 | FR | ppwr | verified | - | - |
| q003 | EN | ppwr | unverified | citation_ids, required_facts | - |
| q004 | FR | ppwr | unverified | citation_ids, context_membership, quotes_verbatim, required_facts, required_gold | - |
| q005 | EN | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q006 | FR | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q007 | EN | ppwr | unverified | citation_ids, quotes_verbatim | - |
| q008 | FR | ppwr | unverified | has_citations, required_facts, required_gold | language_field |
| q009 | EN | ucpd | unverified | quotes_verbatim | - |
| q010 | FR | ucpd | error | schema | - |
| q011 | EN | out_of_scope | unverified | abstention, citation_ids, quotes_verbatim | - |
| q012 | FR | out_of_scope | unverified | abstention, citation_ids, context_membership, quotes_verbatim | - |
| q013 | EN | empco_direct | verified | - | - |
| q014 | FR | empco_direct | unverified | empco_rule, quotes_verbatim, required_facts, required_gold | amending_or_recital_only |
| q015 | EN | ppwr | unverified | quotes_verbatim | - |
| q016 | FR | ppwr | unverified | has_citations, required_facts, required_gold | language_field |
| q017 | EN | empco_via_ucpd | unverified | citation_ids, empco_rule, quotes_verbatim, required_facts, required_gold | amending_or_recital_only |
| q018 | FR | empco_via_ucpd | error | schema | - |
| q019 | EN | empco_via_ucpd | unverified | citation_ids, context_membership, quotes_verbatim, required_gold | - |
| q020 | FR | empco_via_ucpd | unverified | citation_ids, context_membership, empco_rule, quotes_verbatim, required_facts, required_gold | - |

All rates are descriptive (small n). Nothing here is a significance claim.
