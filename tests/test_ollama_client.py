"""OllamaClient against a FAKE local server only. No real Ollama, no model, no paid API."""
import json
import subprocess
import socket
import sys
from pathlib import Path

import pytest

from fake_ollama import FakeOllama
from generation import llm
from generation.answer import FixtureRetriever, answer
from generation.cache import request_key
from generation.config import GenConfig
from generation.llm import GenerationError, LLMRequest, OllamaClient, OllamaUnavailable
from generation.schema import ANSWER_SCHEMA

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "retrieval_fixtures.json"
R = FixtureRetriever(FIX)
QEN = next(k.split("|", 1)[1] for k in R.data if k.startswith("EN|When is a commercial practice"))


def cfg_for(tmp_path, model="fakemodel"):
    c = GenConfig()
    c.model, c.cache_dir = model, tmp_path / "cache"
    return c


def ask(client, cfg, q=QEN, lang="EN"):
    return answer(q, lang, config=cfg, client=client, retriever=R)


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_valid_json_answer_zero_cost_and_usage(tmp_path):
    with FakeOllama() as fk:
        res = ask(OllamaClient("fakemodel", host=fk.url), cfg_for(tmp_path))
    assert res.status == "verified" and res.local is True and res.cost_usd == 0.0
    assert res.usage == {"input_tokens": 123, "output_tokens": 45, "cache_read_input_tokens": 0}
    assert res.model == "fakemodel"
    gen = next(t for t in res.trace if t["step"] == "generate")
    assert gen["cost_usd"] == 0.0 and gen["local"] is True and gen["meta"]["digest"] == "sha256:aaaa1111"


def test_invalid_json_is_an_error_not_a_crash(tmp_path):
    with FakeOllama(behavior="invalid_json") as fk:
        res = ask(OllamaClient("fakemodel", host=fk.url), cfg_for(tmp_path))
    assert res.status == "error" and any("not valid JSON" in w for w in res.warnings)


def test_done_reason_length_raises(tmp_path):
    with FakeOllama(behavior="length") as fk:
        c = OllamaClient("fakemodel", host=fk.url)
        req = LLMRequest("fakemodel", "medium", 4000, "sys", [{"role": "user", "content": "Language: EN\n"}], ANSWER_SCHEMA)
        with pytest.raises(GenerationError, match="length"):
            c.generate(req)
        res = ask(OllamaClient("fakemodel", host=fk.url), cfg_for(tmp_path))
    assert res.status == "error" and any("done_reason=length" in w for w in res.warnings)


def test_http_error_status_raises():
    with FakeOllama(behavior="http_500") as fk:
        c = OllamaClient("fakemodel", host=fk.url)
        with pytest.raises(GenerationError, match="HTTP 500"):
            c.generate(LLMRequest("m", "e", 10, "s", [{"role": "user", "content": "x"}], {}))


def test_unknown_model_is_reported_and_never_pulled():
    with FakeOllama() as fk:
        with pytest.raises(GenerationError, match="never pulls"):
            OllamaClient("nothere", host=fk.url).resolve_digest()


def test_connection_refused_fails_fast_with_clear_message(tmp_path):
    c = OllamaClient("fakemodel", host=f"http://127.0.0.1:{closed_port()}")
    with pytest.raises(OllamaUnavailable, match="ollama serve"):
        c.resolve_digest()
    res = ask(OllamaClient("fakemodel", host=f"127.0.0.1:{closed_port()}"), cfg_for(tmp_path))
    assert res.status == "error" and any("ollama serve" in w for w in res.warnings)


def test_retry_once_on_connection_error_none_on_timeout(monkeypatch):
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise OllamaUnavailable("refused")
    monkeypatch.setattr(llm, "_http_json", refuse)
    with pytest.raises(OllamaUnavailable):
        OllamaClient("m", host="http://127.0.0.1:1").resolve_digest()
    assert len(calls) == 2
    calls.clear()

    def slow(*a, **k):
        calls.append(1)
        raise GenerationError("timed out")
    monkeypatch.setattr(llm, "_http_json", slow)
    with pytest.raises(GenerationError, match="timed out"):
        OllamaClient("m", host="http://127.0.0.1:1").resolve_digest()
    assert len(calls) == 1


def test_timeouts_are_connect_3_read_300():
    c = OllamaClient("m")
    assert (c.connect_timeout, c.read_timeout) == (3.0, 300.0)


def test_non_loopback_host_refused_unless_flag(monkeypatch):
    for bad in ("http://example.com:11434", "http://10.0.0.5:11434", "192.168.1.2", "http://0.0.0.0:11434"):
        with pytest.raises(ValueError, match="non-loopback"):
            OllamaClient("m", host=bad)
    assert OllamaClient("m", host="http://10.0.0.5:11434", allow_remote=True).base == "http://10.0.0.5:11434"
    for ok in ("localhost:11434", "http://127.0.0.1:9", "http://[::1]:11434", "127.0.0.2"):
        OllamaClient("m", host=ok)
    monkeypatch.setenv("OLLAMA_HOST", "http://example.com:11434")
    with pytest.raises(ValueError):
        OllamaClient("m")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:12345")
    assert OllamaClient("m").base == "http://127.0.0.1:12345"
    monkeypatch.delenv("OLLAMA_HOST")
    assert OllamaClient("m").base == "http://127.0.0.1:11434"


def test_request_body_contents(tmp_path):
    with FakeOllama() as fk:
        ask(OllamaClient("fakemodel", host=fk.url, num_ctx=2048, keep_alive="10s", seed=7), cfg_for(tmp_path))
        body = fk.chat_bodies[0]
    assert body["stream"] is False and body["model"] == "fakemodel" and body["keep_alive"] == "10s"
    assert body["format"] == ANSWER_SCHEMA
    assert body["options"] == {"temperature": 0.0, "seed": 7, "num_ctx": 2048, "num_predict": 700}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert llm.JSON_INSTRUCTION in body["messages"][0]["content"]
    assert "effort" not in body and "max_tokens" not in body
    blob = json.dumps(body).lower()
    assert "api_key" not in blob and "authorization" not in blob and "sk-" not in blob


def test_num_predict_capped_by_request_max_tokens():
    c = OllamaClient("m")
    b = c.build_body(LLMRequest("m", "medium", 300, "s", [{"role": "user", "content": "x"}], {}))
    assert b["options"]["num_predict"] == 300


def test_cache_hit_then_miss_on_other_digest(tmp_path):
    cfg = cfg_for(tmp_path)
    with FakeOllama() as fk:
        r1 = ask(OllamaClient("fakemodel", host=fk.url), cfg)
        r2 = ask(OllamaClient("fakemodel", host=fk.url), cfg)
        assert (r1.cache_hit, r2.cache_hit) == (False, True) and len(fk.chat_bodies) == 1
        assert r2.cost_usd == 0.0 and r2.request_hash == r1.request_hash
        fk.models = {"fakemodel:latest": "sha256:bbbb2222"}       # model file changed under the same name
        r3 = ask(OllamaClient("fakemodel", host=fk.url), cfg)
        assert r3.cache_hit is False and len(fk.chat_bodies) == 2 and r3.request_hash != r1.request_hash
        r4 = ask(OllamaClient("fakemodel", host=fk.url, num_ctx=2048), cfg)   # other num_ctx also misses
        assert r4.cache_hit is False and len(fk.chat_bodies) == 3


def test_cache_key_covers_digest_and_options_and_old_keys_unchanged():
    base = dict(model="m", effort="e", max_tokens=1, system_hash="h", messages=[], schema={})
    k0 = request_key(**base)
    ident = {"digest": "d1", "num_ctx": 4096, "num_predict": 700, "temperature": 0.0, "seed": 0}
    k1 = request_key(**base, extra=ident)
    assert k1 != k0
    for f, v in [("digest", "d2"), ("num_ctx", 2048), ("num_predict", 600), ("temperature", 0.5), ("seed", 1)]:
        assert request_key(**base, extra={**ident, f: v}) != k1, f
    assert request_key(**base, extra=None) == k0


def test_zero_cost_flag_replaces_model_name_special_case(tmp_path):
    class Free:
        cacheable, zero_cost = False, True

        def generate(self, req):
            o = json.loads(llm.MockClient().generate(req).text)
            return llm.LLMResponse(text=json.dumps(o), model="not-in-price-table",
                                   usage={"input_tokens": 10**6, "output_tokens": 10**6})

    class Paid(Free):
        zero_cost = False

        def generate(self, req):
            r = super().generate(req)
            r.model = "claude-sonnet-5-5"
            return r
    c = cfg_for(tmp_path, model="claude-sonnet-5-5")
    assert ask(Free(), c).cost_usd == 0.0 and ask(Free(), c).local is True
    paid = ask(Paid(), c)
    assert paid.cost_usd == pytest.approx(12.0) and paid.local is False


def test_mock_and_ollama_are_zero_cost_anthropic_is_not():
    assert llm.MockClient.zero_cost and llm.OllamaClient.zero_cost and not llm.AnthropicClient.zero_cost


def test_requests_and_anthropic_not_imported_at_module_load():
    code = "import sys, generation.llm, generation.cli; assert 'requests' not in sys.modules and 'anthropic' not in sys.modules"
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={"PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_local_profile_values():
    c = GenConfig()
    c.apply_local_profile()
    assert (c.top_k, c.context_token_budget, c.local_profile) == (3, 3500, True)
    assert GenConfig().top_k == 5 and GenConfig().local_profile is False


def test_cli_ollama_flags(monkeypatch, capsys):
    from generation.cli import main
    args = ["ask", "hello question", "--lang", "EN", "--retrieval-fixture", str(FIX)]
    assert main(args + ["--client", "ollama"]) == 2                              # model name required
    monkeypatch.setenv("OLLAMA_HOST", "http://example.com:11434")
    assert main(args + ["--client", "ollama", "--ollama-model", "x"]) == 2       # non-loopback refused
    assert main(args + ["--client", "anthropic"]) == 2                           # budget required, never executed
    assert "non-loopback" in capsys.readouterr().err


def test_cli_ollama_end_to_end_against_fake(monkeypatch, capsys, tmp_path):
    from generation.cli import main
    monkeypatch.chdir(tmp_path)
    with FakeOllama() as fk:
        monkeypatch.setenv("OLLAMA_HOST", fk.url)
        rc = main(["ask", QEN, "--lang", "EN", "--retrieval-fixture", str(FIX), "--client", "ollama",
                   "--ollama-model", "fakemodel", "--local-profile", "--no-cache"])
    out = capsys.readouterr().out
    assert rc == 0 and "status=verified" in out
    assert "local_profile=True" in out and "cost $0.0000 (local model)" in out and "NOT validated" in out
    assert len(fk.chat_bodies) == 1 and fk.chat_bodies[0]["options"]["num_ctx"] == 4096
