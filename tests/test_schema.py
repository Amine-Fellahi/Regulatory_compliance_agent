import copy

from generation.schema import ANSWER_SCHEMA, validate

GOOD = {"language": "EN", "abstain": False, "abstain_reason": "", "answer": "a", "plain_explanation": "p",
        "citations": [{"id": "ucpd:article:6", "parent_id": "ucpd:article:6", "chunk_id": "ucpd:article:6#1",
                       "quote": "q"}],
        "confidence": "high", "caveats": []}


def test_good_is_valid():
    assert validate(GOOD) == []


def test_missing_field():
    x = copy.deepcopy(GOOD)
    del x["plain_explanation"]
    assert validate(x)


def test_extra_property_and_bad_enum():
    x = copy.deepcopy(GOOD)
    x["extra"] = 1
    x["confidence"] = "certain"
    errs = validate(x)
    assert any("unexpected" in e for e in errs) and any("enum" in e for e in errs)


def test_bad_types():
    x = copy.deepcopy(GOOD)
    x["abstain"] = "no"
    x["citations"][0]["quote"] = 5
    assert len(validate(x)) == 2


def test_schema_is_strict_everywhere():
    def walk(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
            for v in s["properties"].values():
                walk(v)
        if s.get("type") == "array":
            walk(s["items"])
    walk(ANSWER_SCHEMA)
