"""Harness proof: check_answers.py flags exactly the expected checks on hand-written right/wrong answers."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "scripts"))
import check_answers as CA  # noqa: E402
import run_answers as RA  # noqa: E402
import score_answers as SA  # noqa: E402

SELF = ROOT / "evaluation" / "answers_selftest"
RUN = SELF / "answers_selftest.jsonl"
EXPECTED = json.loads((SELF / "expected.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows():
    _, _, mismatch, rows = CA.check_run(RUN)
    assert not mismatch
    return {r["key"]: r for r in rows}


def test_every_selftest_record_has_an_expectation(rows):
    assert set(rows) == set(EXPECTED)
    assert len(rows) >= 12


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_selftest_flags_exactly_expected_checks(rows, key):
    got = rows[key]["checks"]
    assert CA.failed(got, "fail") == EXPECTED[key]["fail"], {k: v for k, v in got.items() if not v["ok"]}
    assert CA.failed(got, "warn") == EXPECTED[key]["warn"]


def test_right_answers_are_clean_and_wrong_ones_are_not(rows):
    for k, r in rows.items():
        flagged = bool(CA.failed(r["checks"], "fail") or CA.failed(r["checks"], "warn"))
        assert flagged != k.split("/")[1].startswith("right"), k


def test_sibling_chunk_quote_fails_only_the_quote_check(rows):
    r = rows["q009/wrong_quote_in_sibling_chunk"]["checks"]
    assert not r["quotes_verbatim"]["ok"] and r["citation_ids"]["ok"] and r["context_membership"]["ok"]


def test_hash_mismatch_refused_unless_allowed(tmp_path):
    lines = RUN.read_text(encoding="utf-8").splitlines()
    h = json.loads(lines[0])
    h["questions_sha256"] = "0" * 64
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join([json.dumps(h)] + lines[1:]) + "\n", encoding="utf-8")
    assert CA.main([str(bad)]) == 2
    with pytest.raises(ValueError):
        CA.check_run(bad)
    assert CA.main([str(bad), "--allow-hash-mismatch"]) == 0
    assert CA.check_run(bad, allow_mismatch=True)[2] is True


def test_run_answers_refuses_non_mock_client_and_never_imports_anthropic(capsys):
    assert RA.main(["--client", "anthropic"]) == 2
    assert "not approved in stage 2" in capsys.readouterr().out
    assert "anthropic" not in sys.modules


def test_score_answers_banner_and_rates(tmp_path):
    assert SA.main([str(RUN), "--out-dir", str(tmp_path)]) == 0
    md = next(tmp_path.glob("*_answers_summary.md")).read_text(encoding="utf-8")
    assert md.startswith("SELFTEST")
    s = json.loads(next(tmp_path.glob("*_answers_summary.json")).read_text(encoding="utf-8"))
    assert s["false_accept_rate"]["k"] == 1 and s["false_refusal_rate"]["k"] == 1
    assert s["abstention_split"]["gate"] == 1 and s["abstention_split"]["llm"] >= 1


def test_mock_banner_text():
    b = SA.banner({"client_kind": "mock", "preliminary": True}, 20)
    assert b == ("MOCK RUN: the answers are canned by MockClient, so these numbers test the harness, "
                 "NOT answer quality. PRELIMINARY: draft questions, n=20.")
