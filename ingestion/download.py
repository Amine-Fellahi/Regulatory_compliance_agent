"""Download raw EUR-Lex documents from Cellar into data/raw/<framework_id>/<celex>_<lang>.html."""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "frameworks.yaml"
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.json"

CELLAR = "https://publications.europa.eu/resource/celex/{celex}"
LANG3 = {"EN": "eng", "FR": "fra"}
DELAY = 3
MIN_BYTES = 50_000
MARKERS = ("Article 1", "Article premier", "Article 1er", "Article 1 ")


def validate(data: bytes) -> str | None:
    """Return None if content looks real, else a reason."""
    if len(data) < MIN_BYTES:
        return f"too small ({len(data)} bytes)"
    text = data.decode("utf-8", errors="replace")
    low = text[:2000].lower()
    if "<html" not in low and "<!doctype" not in low:
        return "not HTML"
    if any(w in text[:20000].lower() for w in ("captcha", "challenge-platform", "access denied")):
        return "looks like bot-challenge page"
    if not any(m in text for m in MARKERS + ("oj-ti-art", "title-article-norm")):
        return "no article marker"
    return None


def fetch(session, celex, lang):
    """Return (status, data, final_url, http_status)."""
    r = session.get(
        CELLAR.format(celex=celex),
        headers={"Accept": "application/xhtml+xml", "Accept-Language": LANG3[lang]},
        allow_redirects=True,
        timeout=120,
    )
    return r.status_code, r.content, r.url


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    languages = config["languages"]
    session = requests.Session()
    session.headers["User-Agent"] = "regulatory-rag-ingest/0.1 (research)"
    manifest, done = [], {}
    prev = {}
    if MANIFEST.exists():  # keep url/date of earlier downloads when skipping
        for m in json.loads(MANIFEST.read_text(encoding="utf-8")):
            if m.get("url"):
                prev[(m["framework"], m["celex"], m["lang"])] = m
    first = True

    for fw in config["frameworks"]:
        for doc in fw["documents"]:
            for lang in languages:
                celex = doc.get("lang_overrides", {}).get(lang, {}).get("celex", doc["celex"])
                out = RAW / fw["id"] / f"{celex}_{lang}.html"
                key = (fw["id"], celex, lang)
                entry = {
                    "framework": fw["id"], "configured_celex": doc["celex"], "celex": celex,
                    "lang": lang, "file": str(out.relative_to(ROOT)),
                    "override": celex != doc["celex"],
                }
                if key in done:  # same file already handled in this run
                    manifest.append({**entry, **{k: v for k, v in done[key].items()
                                                 if k in ("status", "bytes", "sha256", "url", "fetched_at", "reason")},
                                     "status": "duplicate_of_other_entry"})
                    continue
                if out.exists():
                    data = out.read_bytes()
                    entry.update(status="skipped_existing", bytes=len(data),
                                 sha256=hashlib.sha256(data).hexdigest(),
                                 url=prev.get(key, {}).get("url"),
                                 fetched_at=prev.get(key, {}).get("fetched_at"),
                                 reason=validate(data))
                else:
                    if not first:
                        time.sleep(DELAY)
                    first = False
                    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    try:
                        code, data, url = fetch(session, celex, lang)
                    except requests.RequestException as e:
                        entry.update(status="error", bytes=0, sha256=None, url=None,
                                     fetched_at=fetched_at, reason=str(e))
                    else:
                        entry.update(url=url, fetched_at=fetched_at, bytes=len(data),
                                     sha256=hashlib.sha256(data).hexdigest())
                        reason = f"HTTP {code}" if code != 200 else validate(data)
                        if reason:
                            entry.update(status="failed", reason=reason)
                        else:
                            out.parent.mkdir(parents=True, exist_ok=True)
                            part = out.with_suffix(".html.part")
                            part.write_bytes(data)
                            part.rename(out)
                            entry.update(status="downloaded", reason=None)
                done[key] = entry
                manifest.append(entry)
                print(f"{entry['status']:18} {fw['id']:6} {celex:22} {lang} {entry['bytes']} {entry['reason'] or ''}")

    RAW.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    bad = [m for m in manifest if m["status"] in ("failed", "error") or m.get("reason")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
