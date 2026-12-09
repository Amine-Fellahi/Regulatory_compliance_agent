import json
from pathlib import Path

from generation.routing import DATE_KEYWORDS, EMPCO_CUES, is_date_intent

QPATH = Path(__file__).resolve().parents[1] / "evaluation" / "questions" / "smoke_v1.draft.jsonl"
QS = {q["qid"]: q for q in map(json.loads, QPATH.read_text().splitlines())}


def test_q013_q014_trigger():
    for qid in ("q013", "q014"):
        assert is_date_intent(QS[qid]["question"], QS[qid]["lang"]), qid


def test_q009_q010_do_not_trigger():
    for qid in ("q009", "q010"):
        assert not is_date_intent(QS[qid]["question"], QS[qid]["lang"]), qid


def test_needs_both_halves():
    assert not is_date_intent("From what date does the PPWR apply?", "EN")          # date word, no EmpCo cue
    assert not is_date_intent("What is a generic environmental claim?", "EN")        # cue, no date word
    assert is_date_intent("When does the EmpCo directive apply?", "EN")
    assert is_date_intent("Quel est le délai de transposition de la directive EmpCo ?", "FR")


def test_constants_are_lists():
    assert set(DATE_KEYWORDS) == set(EMPCO_CUES) == {"EN", "FR"}
    assert all(isinstance(v, list) and v for v in list(DATE_KEYWORDS.values()) + list(EMPCO_CUES.values()))
