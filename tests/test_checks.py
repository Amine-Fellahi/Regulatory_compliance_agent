from generation import checks as C
from generation.answer import HitLike
from generation.config import GenConfig
from generation.context import build_context

CTX = build_context([HitLike(1, "ucpd:article:6", "ucpd:article:6#1", "ucpd"),
                     HitLike(2, "empco:article:4", "empco:article:4#1", "empco"),
                     HitLike(3, "ucpd:recital:1", "ucpd:recital:1", "ucpd")], GenConfig(), "EN")
QUOTE = "A commercial practice shall be regarded as misleading if it contains false information"
assert QUOTE in " ".join(CTX.texts()["ucpd:article:6"].split()), "fixture assumption: article 6 text"
EMPCO_Q = "They shall apply those measures from 27 September 2026"


def cit(pid="ucpd:article:6", cid="ucpd:article:6#1", q=QUOTE):
    return {"id": pid, "parent_id": pid, "chunk_id": cid, "quote": q}


def obj(**kw):
    o = {"language": "EN", "abstain": False, "abstain_reason": "", "answer": "It is misleading when false.",
         "plain_explanation": "p", "citations": [cit()], "confidence": "high", "caveats": []}
    o.update(kw)
    return o


def run(o, **kw):
    kw.setdefault("date_intent", False)
    kw.setdefault("empco_theme", False)
    return C.run_checks(o, lang="EN", ctx=CTX, **kw)


def test_good_answer_passes():
    r = run(obj())
    assert C.hard_ok(r), {k: v for k, v in r.items() if not v.ok}


def test_whitespace_and_nfkc_normalisation():
    q = QUOTE.replace(" ", " \n ", 2)
    assert C.hard_ok(run(obj(citations=[cit(q=q)])))


def test_quote_must_be_in_cited_chunk_not_sibling():
    ct = CTX.chunk_texts()
    assert QUOTE in " ".join(ct["ucpd:article:6#1"].split())
    sibling = " ".join(ct["ucpd:article:6#2"].split())[:80]       # exists in #2 only
    assert sibling not in " ".join(ct["ucpd:article:6#1"].split())
    assert C.hard_ok(run(obj(citations=[cit(cid="ucpd:article:6#2", q=sibling)])))
    r = run(obj(citations=[cit(cid="ucpd:article:6#1", q=sibling)]))     # same parent, wrong chunk
    assert not r["quotes_verbatim"].ok and not C.hard_ok(r)
    assert "ucpd:article:6#1" in r["quotes_verbatim"].detail


# ---- deliberately wrong answers: each must FAIL ----
def test_wrong_invented_id_fails():
    r = run(obj(citations=[cit("ucpd:article:99", "ucpd:article:99#1")]))
    assert not C.hard_ok(r) and not r["context_membership"].ok


def test_wrong_malformed_id_fails():
    assert not run(obj(citations=[cit("article 6", "x")]))["citation_ids"].ok


def test_wrong_fabricated_quote_fails():
    r = run(obj(citations=[cit(q="A practice is misleading whenever the trader feels like it")]))
    assert not C.hard_ok(r) and not r["quotes_verbatim"].ok


def test_wrong_chunk_not_in_context_fails():
    assert not run(obj(citations=[cit(cid="ucpd:article:6#9")]))["context_membership"].ok


def test_wrong_no_citations_fails():
    assert not run(obj(citations=[]))["has_citations"].ok


def test_wrong_extra_field_fails_schema():
    r = run(obj(bonus=1))
    assert not r["schema"].ok and not C.hard_ok(r)


# ---- Issue 1: chunk-suffixed id must fail citation_ids ----
def test_chunk_suffixed_id_fails_citation_ids():
    # e.g. llama3.2 used "ucpd:article:6#2" as `id` instead of "ucpd:article:6"
    bad = {"id": "ucpd:article:6#2", "parent_id": "ucpd:article:6#2",
           "chunk_id": "ucpd:article:6#2", "quote": QUOTE}
    r = run(obj(citations=[bad]))
    assert not r["citation_ids"].ok, "chunk-suffixed id must fail citation_ids"


# ---- Issue 2: wrong-chunk quote (model quotes chunk A, cites chunk B) ----
def test_quote_from_wrong_chunk_fails():
    ct = CTX.chunk_texts()
    # #1 starts with the QUOTE; #2 starts with "2. A commercial practice shall also..."
    chunk2_text = " ".join(ct["ucpd:article:6#2"].split())[:80]
    assert chunk2_text not in " ".join(ct["ucpd:article:6#1"].split())
    # cite chunk_id #1 but supply a quote that only lives in #2 — must fail
    r = run(obj(citations=[cit(cid="ucpd:article:6#1", q=chunk2_text)]))
    assert not r["quotes_verbatim"].ok, "quote from wrong chunk must fail verbatim check"


# ---- Issue 3: abstain with non-empty citations must fail abstain_has_no_citations ----
def test_abstain_with_citations_fails():
    abstained = obj(abstain=True, abstain_reason="not_in_corpus", answer="", plain_explanation="",
                    citations=[cit()])
    r = run(abstained)
    assert not r["abstain_has_no_citations"].ok, "abstain with citations must fail"


def test_abstain_no_citations_passes():
    abstained = obj(abstain=True, abstain_reason="not_in_corpus", answer="", plain_explanation="",
                    citations=[])
    r = run(abstained)
    assert r["abstain_has_no_citations"].ok, "abstain with empty citations must pass"


def test_wrong_three_quotes_same_id_fails():
    assert not run(obj(citations=[cit()] * 3))["quotes_verbatim"].ok


def test_wrong_missing_required_fact_fails():
    r = run(obj(), answer_checks={"must_contain_any": [["2030"]]})
    assert not r["required_facts"].ok and not C.hard_ok(r, evaluation=True)


def test_required_fact_or_and_semantics():
    assert C.required_facts("misleading", [["misleading", "deceive"]]).ok
    assert not C.required_facts("misleading", [["misleading"], ["2030"]]).ok


def test_wrong_gold_not_cited_fails():
    assert not run(obj(), gold_required=["ppwr:article:25"])["required_gold"].ok


def test_wrong_abstention_vs_expected():
    assert not run(obj(), expected_behavior="abstain")["abstention"].ok
    ab = obj(abstain=True, abstain_reason="not_in_corpus", answer="", plain_explanation="", citations=[])
    assert run(ab, expected_behavior="abstain")["abstention"].ok
    assert not run(ab, expected_behavior="answer")["abstention"].ok


def test_abstain_with_citations_fails():
    r = run(obj(abstain=True, abstain_reason="not_in_corpus"))
    assert not r["abstain_has_no_citations"].ok


def test_wrong_language_detected():
    fr = "Une pratique commerciale est réputée trompeuse si elle contient des informations fausses et qui le trompent"
    assert C.detect_language(fr) == "FR"
    assert not run(obj(answer=fr))["language"].ok          # soft warning only
    assert "language" not in C.RUNTIME_HARD


def test_empco_rule_dates_need_article_4():
    o = obj(answer="Member States apply from 27 September 2026.")
    assert not run(o)["empco_rule"].ok
    o2 = obj(answer="Member States apply from 27 September 2026.",
             citations=[cit("empco:article:4", "empco:article:4#1", EMPCO_Q)])
    assert run(o2, date_intent=True)["empco_rule"].ok


def test_empco_rule_theme_answer_must_cite_ucpd():
    emp = cit("empco:article:4", "empco:article:4#1", EMPCO_Q)
    assert not run(obj(answer="x", citations=[emp]), empco_theme=True)["empco_rule"].ok
    assert run(obj(answer="x", citations=[emp, cit()]), empco_theme=True)["empco_rule"].ok


def test_date_question_must_cite_article_4():
    assert not run(obj(), date_intent=True)["empco_rule"].ok


def test_recital_only_warning():
    q = CTX.texts()["ucpd:recital:1"].split(".")[0]
    r = run(obj(citations=[cit("ucpd:recital:1", "ucpd:recital:1", q)]))
    assert not r["amending_or_recital_only"].ok
    assert "amending_or_recital_only" not in C.RUNTIME_HARD      # warning, not a hard failure
