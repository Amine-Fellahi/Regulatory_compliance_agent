import json
import sys
from pathlib import Path

import pytest

from generation.answer import FixtureRetriever, answer
from generation.cache import DiskCache
from generation.config import GenConfig
from generation.llm import AnthropicClient, BudgetGuard, LLMResponse, MockClient, ReplayClient

FIX = Path(__file__).parent / "fixtures" / "retrieval_fixtures.json"
R = FixtureRetriever(FIX)


def q(prefix):
    lang, rest = prefix.split("|", 1)
    return lang, [k.split("|", 1)[1] for k in R.data if k.startswith(f"{lang}|{rest}")][0]


def run(prefix, client=None, cfg=None):
    lang, text = q(prefix)
    return answer(text, lang, config=cfg or GenConfig(), client=client or MockClient(), retriever=R)


def test_ucpd_en_mock_verified_and_cites_top1():
    res = run("EN|When is a commercial practice")
    assert res.status == "verified" and res.citations[0]["parent_id"] == "ucpd:article:6"
    assert res.cost_usd == 0 and res.model == "mock"
    assert [t["step"] for t in res.trace] == ["route", "retrieve", "gate", "assemble", "generate", "verify"]
    assert "Disclaimer" in res.final_text


def test_ppwr_fr_mock_verified_french_text():
    res = run("FR|À partir de quand les emballages")
    assert res.status == "verified" and res.citations[0]["parent_id"] == "ppwr:article:12"
    assert "Avertissement" in res.final_text


def test_gate_refuses_without_llm_call():
    class Boom:
        cacheable = False

        def generate(self, req):
            raise AssertionError("LLM must not be called")
    res = run("EN|What is the capital of Australia", client=Boom())
    assert res.status == "refused_gate" and res.abstained_by == "gate"
    assert res.cost_usd == 0 and res.request_hash is None


def test_date_question_triggers_second_pass_and_label():
    res = run("EN|From what date must Member States")
    assert res.retrieval["date_intent"] is True
    assert "empco:article:4" in res.context_ids
    assert res.retrieval["date_pass_hits"]          # second pass ran


def test_non_date_question_has_no_second_pass():
    res = run("EN|When is a commercial practice")
    assert res.retrieval["date_intent"] is False and res.retrieval["date_pass_hits"] == []


def test_failed_citation_check_marks_unverified_no_retry():
    calls = []

    class Bad:
        cacheable = False

        def generate(self, req):
            calls.append(1)
            o = json.loads(MockClient().generate(req).text)
            o["citations"][0]["quote"] = "this text is not in the law"
            return LLMResponse(text=json.dumps(o), model="x", usage={})
    res = run("EN|When is a commercial practice", client=Bad())
    assert res.status == "unverified" and len(calls) == 1
    assert any("citation check failed" in w for w in res.warnings)


def test_llm_abstain_sets_abstained_by_llm():
    class Abst:
        cacheable = False

        def generate(self, req):
            o = {"language": "EN", "abstain": True, "abstain_reason": "not_in_corpus", "answer": "",
                 "plain_explanation": "", "citations": [], "confidence": "low", "caveats": []}
            return LLMResponse(text=json.dumps(o), model="x", usage={})
    res = run("EN|How many days does a consumer", client=Abst())
    assert res.status == "abstained" and res.abstained_by == "llm" and res.abstain_reason == "not_in_corpus"
    assert "do not contain the answer" in res.final_text


def test_replay_client_hit_and_miss(tmp_path):
    cfg = GenConfig()
    cfg.cache_dir = tmp_path
    first = run("EN|When is a commercial practice", cfg=cfg)
    canned = MockClient().generate(type("Req", (), {"messages": [{"content": first.rendered_user_message}]})())
    DiskCache(tmp_path).put(first.request_hash, {"response": {"text": canned.text, "model": "m", "usage": {}}})
    res = run("EN|When is a commercial practice", client=ReplayClient(DiskCache(tmp_path)), cfg=cfg)
    assert res.cache_hit and res.status == "verified"
    cfg2 = GenConfig()
    cfg2.cache_dir = tmp_path / "empty"
    res2 = run("EN|When is a commercial practice", client=ReplayClient(DiskCache(cfg2.cache_dir)), cfg=cfg2)
    assert res2.status == "error"


def test_anthropic_client_is_lazy_and_needs_budget():
    assert "anthropic" not in sys.modules
    with pytest.raises(ValueError):
        AnthropicClient(None, GenConfig())
    with pytest.raises(ValueError):
        BudgetGuard(None)


def test_requires_explicit_client_and_retriever():
    with pytest.raises(ValueError):
        answer("x", "EN")


def test_cli_live_requires_budget():
    from generation.cli import main
    assert main(["ask", "hi there question", "--lang", "EN", "--retrieval-fixture", str(FIX)]) == 2


def test_mock_quote_is_verbatim_in_cited_chunk_for_every_fixture():
    for key in R.data:
        lang, text = key.split("|", 1)
        res = run(f"{lang}|{text[:25]}")
        if res.citations:
            assert res.checks["quotes_verbatim"]["ok"], (key, res.checks["quotes_verbatim"])
