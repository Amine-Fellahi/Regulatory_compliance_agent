"""A fake Ollama server (stdlib http.server) bound to 127.0.0.1 on an ephemeral port. No real model, no network
beyond loopback. Serves GET /api/tags and POST /api/chat. Used only by tests."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from generation.llm import MockClient


class FakeOllama:
    def __init__(self, models=None, behavior="ok", prompt_tokens=123, eval_tokens=45):
        self.models = models if models is not None else {"fakemodel:latest": "sha256:aaaa1111"}
        self.behavior = behavior            # ok | invalid_json | length | http_500
        self.prompt_tokens, self.eval_tokens = prompt_tokens, eval_tokens
        self.chat_bodies, self.tags_calls = [], 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/api/tags":
                    outer.tags_calls += 1
                    self._send(200, {"models": [{"name": n, "model": n, "digest": d} for n, d in outer.models.items()]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/api/chat":
                    return self._send(404, {"error": "not found"})
                outer.chat_bodies.append(body)
                if outer.behavior == "http_500":
                    return self._send(500, {"error": "boom"})
                text = MockClient().generate(SimpleNamespace(messages=body["messages"][-1:])).text
                done = "stop"
                if outer.behavior == "invalid_json":
                    text = "this is not json {"
                elif outer.behavior == "length":
                    text, done = text[:40], "length"
                self._send(200, {"model": body["model"], "message": {"role": "assistant", "content": text},
                                 "done": True, "done_reason": done, "prompt_eval_count": outer.prompt_tokens,
                                 "eval_count": outer.eval_tokens})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()
