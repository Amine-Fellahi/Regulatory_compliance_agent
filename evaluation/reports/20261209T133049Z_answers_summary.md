MOCK RUN: the answers are canned by MockClient, so these numbers test the harness, NOT answer quality. PRELIMINARY: draft questions, n=20.

# Answer evaluation summary, run 20261209T132928Z

- client: mock (model id claude-sonnet-5-5); questions: `evaluation/questions/smoke_v1.draft.jsonl` (sha256 d08f4e938f17); n=20
- index manifest sha256 4c7d1e1e44a5; system prompt sha256 5aee57872c79
- gate floor {'EN': 0.45, 'FR': 0.45} calibrated=False (placeholder unless True)

## Headline

- clean answers (no failed check): 0% (0/20)
- refusal rate: 0% (0/20); false-refusal (in-scope refused): 0% (0/18); false-accept (out-of-scope answered): 100% (2/2)
- abstention split: {'gate': 0, 'llm': 0}; runtime status counts: {'unverified': 2, 'verified': 18}
- EN/FR pair agreement (both twins clean): 0/10 pairs (one twin only: 0, neither: 10)
- cost/usage: $0.0000, input 0 tok, output 0 tok, cache reads 0 tok, cache hits 0, served models ['mock']

## Per-check pass rate (applicable records only)

| check | severity | pass |
|---|---|---|
| schema | fail | 100% (20/20) |
| has_citations | fail | 100% (20/20) |
| citation_ids | fail | 100% (20/20) |
| context_membership | fail | 100% (20/20) |
| quotes_verbatim | fail | 100% (20/20) |
| abstain_has_no_citations | fail | n/a |
| empco_rule | fail | 70% (14/20) |
| abstention | fail | 90% (18/20) |
| required_facts | fail | 0% (0/18) |
| required_gold | fail | 61% (11/18) |
| disclaimer | fail | 100% (20/20) |
| amending_or_recital_only | warn | 70% (14/20) |
| language | warn | 100% (20/20) |
| language_field | warn | 100% (20/20) |
| runtime_verified | metric | 90% (18/20) |

## By category

| group | n | clean | abstained |
|---|---|---|---|
| empco_direct | 2 | 0% (0/2) | 0% (0/2) |
| empco_via_ucpd | 4 | 0% (0/4) | 0% (0/4) |
| out_of_scope | 2 | 0% (0/2) | 0% (0/2) |
| ppwr | 10 | 0% (0/10) | 0% (0/10) |
| ucpd | 2 | 0% (0/2) | 0% (0/2) |

## By language

| group | n | clean | abstained |
|---|---|---|---|
| EN | 10 | 0% (0/10) | 0% (0/10) |
| FR | 10 | 0% (0/10) | 0% (0/10) |

## Per question

| question | lang | category | status | failed | warned |
|---|---|---|---|---|---|
| q001 | EN | ppwr | verified | required_facts, required_gold | - |
| q002 | FR | ppwr | verified | required_facts | - |
| q003 | EN | ppwr | verified | required_facts | - |
| q004 | FR | ppwr | verified | required_facts | - |
| q005 | EN | ppwr | verified | required_facts | - |
| q006 | FR | ppwr | verified | required_facts | - |
| q007 | EN | ppwr | verified | required_facts | - |
| q008 | FR | ppwr | verified | required_facts | - |
| q009 | EN | ucpd | verified | required_facts | - |
| q010 | FR | ucpd | verified | required_facts | - |
| q011 | EN | out_of_scope | verified | abstention | amending_or_recital_only |
| q012 | FR | out_of_scope | verified | abstention | - |
| q013 | EN | empco_direct | unverified | empco_rule, required_facts, required_gold | - |
| q014 | FR | empco_direct | unverified | empco_rule, required_facts, required_gold | amending_or_recital_only |
| q015 | EN | ppwr | verified | required_facts | - |
| q016 | FR | ppwr | verified | required_facts | - |
| q017 | EN | empco_via_ucpd | verified | empco_rule, required_facts, required_gold | amending_or_recital_only |
| q018 | FR | empco_via_ucpd | verified | empco_rule, required_facts, required_gold | amending_or_recital_only |
| q019 | EN | empco_via_ucpd | verified | empco_rule, required_facts, required_gold | amending_or_recital_only |
| q020 | FR | empco_via_ucpd | verified | empco_rule, required_facts, required_gold | amending_or_recital_only |

All rates are descriptive (small n). Nothing here is a significance claim.
