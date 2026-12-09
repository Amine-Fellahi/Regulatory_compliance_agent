"""Local web server for the retrieval-only HTML demo. Loopback only. No LLM, no cost.

    PYTHONPATH=. .venv-retrieval/bin/python -m generation.server [--port 8080]

Loads BGE-M3 once on startup. Serves:
  GET  /                -> generation/static/index.html
  GET  /api/health      -> {"ok": true}
  POST /api/search      -> JSON body {"question", "lang", "top_k", "mode"} -> run_query() result
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent / "static"
_retriever = None
_cfg = None


def _get_retriever():
    global _retriever, _cfg
    if _retriever is None:
        from .cli import default_retriever
        from .config import GenConfig
        _retriever = default_retriever()
        _cfg = GenConfig()
    return _retriever, _cfg


class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        print(f"[server] {self.address_string()} {fmt % args}", file=sys.stderr)

    def _reject_non_loopback(self) -> bool:
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", ""):
            self._json(400, {"error": "non-loopback Host rejected"})
            return True
        return False

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:" + str(self.server.server_address[1]))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, code: int, body: bytes, ctype="text/html; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self._reject_non_loopback():
            return
        if self.path in ("/", "/index.html"):
            p = STATIC_DIR / "index.html"
            if not p.exists():
                self._json(404, {"error": "index.html not found"})
                return
            self._html(200, p.read_bytes())
        elif self.path == "/api/health":
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self._reject_non_loopback():
            return
        if self.path != "/api/search":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length))
        except Exception:
            self._json(400, {"error": "invalid JSON body"})
            return
        question = body.get("question", "").strip()
        lang = body.get("lang", "EN").upper()
        top_k = int(body.get("top_k", 5))
        mode = body.get("mode", "hybrid")
        if not question:
            self._json(400, {"error": "question must not be empty"})
            return
        if lang not in ("EN", "FR"):
            self._json(400, {"error": "lang must be EN or FR"})
            return
        if mode not in ("hybrid", "dense"):
            self._json(400, {"error": "mode must be hybrid or dense"})
            return
        if not (1 <= top_k <= 20):
            self._json(400, {"error": "top_k must be 1–20"})
            return
        try:
            retriever, cfg = _get_retriever()
            from .retrieve import run_query
            result = run_query(question, lang, retriever, cfg, top_k=top_k, mode=mode)
            # Drop chunk_texts from each hit to keep response small
            for h in result.get("hits", []):
                h.pop("chunk_texts", None)
            for h in result.get("date_pass_hits", []):
                h.pop("chunk_texts", None)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            self._json(500, {"error": str(e)})
            return
        self._json(200, result)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    a = ap.parse_args(argv)
    print(f"[server] loading retriever (BGE-M3, CPU)…", file=sys.stderr)
    _get_retriever()
    addr = ("127.0.0.1", a.port)
    httpd = HTTPServer(addr, Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"[server] ready → {url}", file=sys.stderr)
    print(f"[server] open {url} in your browser", file=sys.stderr)
    print(f"[server] Ctrl-C to stop", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] stopped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
