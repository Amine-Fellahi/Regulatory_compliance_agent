"""Retrieval-only CLI, offline: FixtureRetriever (saved retrieval), no model load, no LLM."""
import io
import json
from pathlib import Path

import pytest

from generation import retrieve as RT
from generation.answer import FixtureRetriever, HitLike, SearchLike
from generation.config import GenConfig
from generation.disclaimer import DISCLAIMER

FIX = Path(__file__).parent / "fixtures" / "retrieval_fixtures.json"
R = FixtureRetriever(FIX)


def qtext(prefix):
    return next(k.split("|", 1)[1] for k in R.data if k.startswith(prefix))


def run(argv, capsys, retriever=R):
    rc = RT.main(argv, retriever=retriever)
    return rc, capsys.readouterr().out


def test_en_text_output_has_fields_and_disclaimer(capsys):
    rc, out = run([qtext("EN|When is a commercial practice"), "--lang", "EN"], capsys)
    assert rc == 0
    assert "#1  ucpd:article:6  [UCPD]  Article 6 - Misleading actions" in out
    assert "dense_cosine=0.765" in out and "amending=no" in out
    assert "[MATCHED CHUNK ucpd:article:6#2]" in out
    assert "2. A commercial practice shall also be regarded as misleading" in out
    assert DISCLAIMER["EN"] in out and "NO CONFIDENT MATCH" not in out


def test_fr_output_uses_french_disclaimer(capsys):
    rc, out = run([qtext("FR|Quand une pratique"), "--lang", "FR"], capsys)
    assert rc == 0 and DISCLAIMER["FR"] in out and "ucpd:article:6" in out and "Avertissement" in out


def test_full_text_shows_all_chunks_short_is_marked_truncated(capsys):
    q = qtext("EN|When is a commercial practice")
    _, short = run([q, "--lang", "EN", "--top-k", "1"], capsys)
    _, full = run([q, "--lang", "EN", "--top-k", "1", "--full-text"], capsys)
    assert "truncated, use --full-text" in short and "this parent has 2 chunks" in short
    assert "1. A commercial practice shall be regarded as misleading" in full and len(full) > len(short)
    assert "1. A commercial practice shall be regarded as misleading" not in short
    assert "truncated" not in full


def test_gate_hides_hits_and_prints_exact_message(capsys):
    _, out = run([qtext("EN|What is the capital"), "--lang", "EN"], capsys)
    assert "NO CONFIDENT MATCH (top1_dense_cosine=0.31 < 0.45, floor UNCALIBRATED)" in out
    assert "hits hidden" in out and "#1" not in out and DISCLAIMER["EN"] in out


def test_show_anyway_lists_hits_below_floor(capsys):
    _, out = run([qtext("EN|What is the capital"), "--lang", "EN", "--show-anyway"], capsys)
    assert "NO CONFIDENT MATCH" in out and "#1  ppwr:article:67" in out


def test_json_shape(capsys):
    _, out = run([qtext("EN|When is a commercial practice"), "--lang", "EN", "--json", "--top-k", "2"], capsys)
    d = json.loads(out)
    assert {"question", "lang", "top1_dense_cosine", "gate", "hits", "disclaimer", "empco_theme"} <= set(d)
    assert d["gate"] == {"passed": True, "floor": 0.45, "calibrated": False, "reason": "ok"}
    h = d["hits"][0]
    assert {"rank", "parent_id", "framework", "label", "dense_cosine", "is_amending", "text"} <= set(h)
    assert h["parent_id"] == "ucpd:article:6" and h["text"].startswith("1. A commercial practice")
    assert len(d["hits"]) == 2


def test_json_gate_failure_has_no_hits(capsys):
    _, out = run([qtext("EN|What is the capital"), "--lang", "EN", "--json"], capsys)
    d = json.loads(out)
    assert d["gate"]["passed"] is False and d["hits"] == [] and d["hits_hidden"] is True


def test_empco_theme_note_and_date_pass(capsys):
    _, out = run([qtext("EN|From what date must Member States"), "--lang", "EN"], capsys)
    assert "EmpCo) amends the UCPD" in out
    assert "second pass" in out and "empco:article:4" in out


def test_empco_theme_lists_ucpd_hits_first_keeping_ranks(capsys):
    h = lambda r, pid, fw: HitLike(rank=r, parent_id=pid, chunk_id=pid + "#1" if pid.endswith(":6") else pid,
                                   framework=fw, dense_cosine=0.7)

    class Fake:
        def search(self, q, lang, **kw):
            return SearchLike(q, lang, "hybrid", 0.8, [h(1, "empco:recital:11", "empco"), h(2, "ucpd:article:6", "ucpd")])
    res = RT.run_query("What does EmpCo say about greenwashing?", "EN", Fake(), GenConfig())
    assert [(x["parent_id"], x["rank"]) for x in res["hits"]] == [("ucpd:article:6", 2), ("empco:recital:11", 1)]
    assert res["empco_theme"] is True and res["date_intent"] is False


def test_bad_framework_rejected(capsys):
    with pytest.raises(SystemExit):
        RT.main(["q", "--lang", "EN", "--frameworks", "gdpr"], retriever=R)


def test_repl_keeps_retriever_and_switches_language(capsys, monkeypatch):
    calls = []

    class Counting:
        def search(self, *a, **k):
            calls.append(a[1])
            return R.search(*a, **k)
    lines = io.StringIO(qtext("EN|When is a commercial practice") + "\n:lang FR\n" + qtext("FR|Quand une pratique") + "\n:q\n")
    monkeypatch.setattr("sys.stdin", lines)
    rc, out = run(["--lang", "EN", "--repl"], capsys, retriever=Counting())
    assert rc == 0 and calls == ["EN", "FR"]
    assert DISCLAIMER["EN"] in out and DISCLAIMER["FR"] in out


def test_no_llm_or_network_modules_needed():
    import sys
    assert "anthropic" not in sys.modules
