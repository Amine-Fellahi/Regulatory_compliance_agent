"""On-disk response cache keyed by hash(model + effort + max_tokens + system hash + rendered messages + schema)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def request_key(model: str, effort: str, max_tokens: int, system_hash: str, messages: list, schema: dict,
                extra: dict | None = None) -> str:
    """extra: backend identity (Ollama: model digest, num_ctx, num_predict, temperature, seed). None keeps old keys."""
    d = {"model": model, "effort": effort, "max_tokens": max_tokens, "system_hash": system_hash,
         "messages": messages, "schema": schema}
    if extra:
        d["extra"] = extra
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False)
    return sha256_text(blob)


class DiskCache:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def _p(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._p(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, key: str, record: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._p(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(self._p(key))
