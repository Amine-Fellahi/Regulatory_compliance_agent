"""dump_retrieval_fixture + run_answers --client ollama against the FAKE server; check/score handle the new header."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
import check_answers as CA  # noqa: E402
import dump_retrieval_fixture as DUMP  # noqa: E402
import run_answers as RA  # noqa: E402
import score_answers as SA  # noqa: E402
from fake_ollama import FakeOllama  # noqa: E402
from generation.answer import FixtureRetriever, HitLike, SearchLike  # noqa: E402
from generation.config import GenConfig  # noqa: E402

DRAFT = ROOT / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
QS = [json.loads(l) for l in DRAFT.read_text(encoding="utf-8").splitlines() if l.strip()]


class FakeRetriever:
    """Same interface as Retriever; always returns UCPD Article 6 first (real parent id, so context loads)."""

    def __init__(self):
        self.calls = []

    def search(self, query, lang, *, mode="hybrid", top_k=5, frameworks=None, include_amending=True, collapse=True):
        self.calls.append((query, frameworks))
        pid = "empco:article:4" if frameworks == ["empco"] else "ucpd:article:6"
        h = HitLike(rank=1, parent_id=pid, chunk_id=pid + ("" if frameworks else "#1"), framework=pid.split(":")[0],
                    lang=lang, score=0.03, dense_cosine=0.8, is_amending=False, amends=[], n_chunks_matched=1)
        return SearchLike(query, lang, mode, 0.8, [h])


def test_dump_writes_fixture_loadable_by_fixture_retriever(tmp_path):
    out = tmp_path / "fx.json"
    fr = FakeRetriever()
    n = DUMP.dump(QS, fr, GenConfig(), out)
    assert n == len(QS)
    d = json.loads(out.read_text(encoding="utf-8"))
    q = QS[0]
    e = d["entries"][f"{q['lang']}|{q['question']}"]
    assert e["primary"]["hits"][0]["parent_id"] == "ucpd:article:6" and "text" not in e["primary"]["hits"][0]
    res = FixtureRetriever(out).search(q["question"], q["lang"], top_k=1)
    assert res.hits[0].parent_id == "ucpd:article:6" and res.top1_dense_cosine == 0.8
    with pytest.raises(FileExistsError):
        DUMP.dump(QS, fr, GenConfig(), out)
    assert any(f == ["empco"] for _, f in fr.calls)      # date pass ran for at least one date-intent question


def test_run_answers_refuses_anthropic_and_needs_model(capsys):
    assert RA.main(["--client", "anthropic"]) == 2
    assert RA.main(["--client", "ollama"]) == 2


def test_run_answers_ollama_against_fake_then_check_and_score(tmp_path, monkeypatch, capsys):
    fx = tmp_path / "fx.json"
    DUMP.dump(QS, FakeRetriever(), GenConfig(), fx)
    run_id = "20990101T000000Z"
    out = ROOT / "evaluation" / "runs" / f"answers_{run_id}_ollama-fakemodel.jsonl"
    assert not out.exists()
    try:
        with FakeOllama() as fk:
            monkeypatch.setenv("OLLAMA_HOST", fk.url)
            rc = RA.main([str(DRAFT), "--client", "ollama", "--model", "fakemodel", "--local-profile",
                          "--retrieval-fixture", str(fx), "--cache-dir", str(tmp_path / "cache"), "--run-id", run_id])
        assert rc == 0 and out.exists()
        lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        h = lines[0]
        assert h["client_kind"] == "ollama" and h["served_model"] == "fakemodel:latest" and h["model_digest"] == "sha256:aaaa1111"
        assert h["num_ctx"] == 4096 and h["local_profile"] is True and h["cost_note"] == "cost $0.0000 (local model)"
        assert h["banner"].startswith("LOCAL MODEL RUN: PRELIMINARY: draft questions, n=20, small local model")
        assert "LOCAL PROFILE" in h["banner"]
        assert h["config"]["top_k"] == 3 and h["config"]["context_token_budget"] == 3500
        recs = lines[1:]
        assert len(recs) == len(QS) and all(r["result"]["cost_usd"] == 0.0 for r in recs)
        assert any(r["result"]["local"] for r in recs)
        # check_answers / score_answers run on the new header unchanged in structure
        header, _, mismatch, rows = CA.check_run(out)
        assert not mismatch and len(rows) == len(QS)
        capsys.readouterr()
        assert CA.main([str(out)]) == 0
        assert "LOCAL MODEL RUN" in capsys.readouterr().out
        assert "LOCAL MODEL RUN" in SA.banner(header, len(QS)) and "LOCAL PROFILE" in SA.banner(header, len(QS))
        _, qpath, mm, rows2 = CA.check_run(out)
        summ = SA.summarise(header, rows2, qpath, mm)
        md = SA.markdown(summ)
        assert summ["client_kind"] == "ollama" and summ["cost_usage"]["cost_usd_total"] == 0.0
        assert "(local model)" in md and md.startswith("LOCAL MODEL RUN")
    finally:
        out.unlink(missing_ok=True)
