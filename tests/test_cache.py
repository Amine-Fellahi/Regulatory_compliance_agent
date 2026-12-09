from generation.cache import DiskCache, request_key


def test_key_is_sensitive_to_every_part():
    base = dict(model="m", effort="medium", max_tokens=10, system_hash="h",
                messages=[{"role": "user", "content": "x"}], schema={"a": 1})
    k = request_key(**base)
    assert k == request_key(**base)
    for field, val in [("model", "m2"), ("effort", "high"), ("max_tokens", 11), ("system_hash", "h2"),
                       ("messages", [{"role": "user", "content": "y"}]), ("schema", {"a": 2})]:
        assert request_key(**{**base, field: val}) != k, field


def test_roundtrip(tmp_path):
    c = DiskCache(tmp_path / "cache")
    assert c.get("abc") is None
    c.put("abc", {"response": {"text": "{}"}})
    assert c.get("abc") == {"response": {"text": "{}"}}
