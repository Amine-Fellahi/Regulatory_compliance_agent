"""Retrieval-only CLI: shows the exact legal text the retriever finds. No LLM, no network, no cost.

    PYTHONPATH=. .venv-retrieval/bin/python -m generation.retrieve "question" --lang EN|FR
        [--top-k 5] [--mode hybrid|dense] [--frameworks ucpd,empco,ppwr] [--include-amending]
        [--json] [--full-text] [--show-anyway] [--repl]

Per hit: rank, parent id, framework, article label, dense cosine, amending flag, and the exact parent text from
data/chunks (the matched chunk is marked; text is truncated unless --full-text). If the top-1 dense cosine is below
the gate floor (0.45, UNCALIBRATED placeholder) the tool prints NO CONFIDENT MATCH and hides the hits unless
--show-anyway. For EmpCo-theme questions, UCPD hits are listed first and a note says EmpCo amends the UCPD.
General legal information only, not legal advice. The ranking is evaluated only on a small PRELIMINARY draft set.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import gate, routing
from .config import GenConfig
from .context import FRAMEWORKS, load_parents
from .disclaimer import DISCLAIMER, LABELS

TRUNC_CHARS = 700
EMPCO_NOTE = {
    "EN": ("Note: Directive (EU) 2024/825 (EmpCo) amends the UCPD. The substantive rules for green claims sit in the "
           "UCPD articles and Annex I listed first; the EmpCo text mostly records what changed and the application dates."),
    "FR": ("Note : la directive (UE) 2024/825 (EmpCo) modifie la PPDC. Les regles de fond sur les allegations "
           "environnementales figurent dans les articles de la PPDC et l'annexe I listes en premier ; le texte EmpCo "
           "indique surtout ce qui a change et les dates d'application."),
}
NO_MATCH_FR = "AUCUNE CORRESPONDANCE FIABLE"


def article_label(rows: list | None, parent_id: str) -> tuple[str, str]:
    if not rows:
        return parent_id.split(":", 1)[-1], ""
    r = rows[0]
    label = r.get("number_label") or f"{r['part'].capitalize()} {r['number']}"
    return label, r.get("title") or ""


def hit_record(h, parents: dict, *, full_text: bool) -> dict:
    rows = parents.get(h.parent_id)
    label, title = article_label(rows, h.parent_id)
    if rows:
        parts = [r["text"] for r in rows]
        text = "\n".join(parts)
        matched = next((r["text"] for r in rows if r["chunk_id"] == h.chunk_id), h.text)
        n_chunks = len(rows)
    else:
        text, matched, n_chunks = h.text, h.text, 1
    return {"rank": h.rank, "parent_id": h.parent_id, "framework": h.framework, "label": label, "title": title,
            "dense_cosine": h.dense_cosine, "is_amending": bool(h.is_amending), "chunk_id": h.chunk_id,
            "n_chunks": n_chunks, "text": text, "matched_text": matched,
            "chunk_texts": ({r["chunk_id"]: r["text"] for r in rows} if rows else {h.chunk_id: h.text})}


def render_hit_text(rec: dict, full_text: bool) -> str:
    """Exact text from the corpus. Full: every chunk, the matched one marked. Short: only the matched chunk (marked),
    cut at TRUNC_CHARS with an explicit marker, plus a note on the remaining chunks."""
    cts = rec["chunk_texts"]
    if full_text:
        out = []
        for cid, t in cts.items():
            out.append((f"[MATCHED CHUNK {cid}]\n" if cid == rec["chunk_id"] else "") + t)
        return "\n".join(out)
    t = rec["matched_text"]
    cut = len(t) > TRUNC_CHARS
    if cut:
        t = t[:TRUNC_CHARS].rsplit(" ", 1)[0]
    s = f"[MATCHED CHUNK {rec['chunk_id']}]\n{t}" + (" [... truncated, use --full-text]" if cut else "")
    if rec["n_chunks"] > 1:
        s += f"\n[this parent has {rec['n_chunks']} chunks; showing the matched one, use --full-text for all]"
    return s


def run_query(question: str, lang: str, retriever, cfg: GenConfig, *, top_k=None, mode=None, frameworks=None,
              include_amending=False, full_text=False, show_anyway=False) -> dict:
    top_k = top_k or cfg.top_k
    mode = mode or cfg.mode
    sr = retriever.search(question, lang, mode=mode, top_k=top_k, frameworks=frameworks,
                          include_amending=include_amending)
    dk, ec = routing.date_keywords_found(question, lang), routing.empco_cues_found(question, lang)
    date_intent = bool(dk) and bool(ec) and frameworks is None
    date_hits = []
    if date_intent:
        date_hits = list(retriever.search(question, lang, mode=mode, top_k=cfg.date_pass_top_k, frameworks=["empco"],
                                          include_amending=True).hits)
    g = gate.check(sr.top1_dense_cosine, lang, cfg)
    parents = load_parents(lang, cfg.chunks_dir)
    hits = [hit_record(h, parents, full_text=full_text) for h in sr.hits]
    empco_theme = bool(ec)
    if empco_theme:   # display only: UCPD first (stable), original ranks are kept
        hits.sort(key=lambda r: 0 if r["framework"] == "ucpd" else 1)
    return {"question": question, "lang": lang, "mode": mode, "top_k": top_k, "frameworks": frameworks,
            "include_amending": include_amending, "top1_dense_cosine": sr.top1_dense_cosine,
            "gate": {"passed": g.passed, "floor": g.floor, "calibrated": cfg.gate_floor_calibrated, "reason": g.reason},
            "hits_hidden": (not g.passed) and not show_anyway, "empco_theme": empco_theme,
            "date_intent": date_intent, "hits": hits,
            "date_pass_hits": [hit_record(h, parents, full_text=full_text) for h in date_hits],
            "disclaimer": DISCLAIMER[lang]}


def no_match_line(res: dict) -> str:
    t, f = res["top1_dense_cosine"], res["gate"]["floor"]
    detail = "no candidates" if t is None else f"top1_dense_cosine={t:.2f} < {f:.2f}"
    cal = "floor UNCALIBRATED" if not res["gate"]["calibrated"] else "floor calibrated"
    return f"NO CONFIDENT MATCH ({detail}, {cal})"


def format_result(res: dict, *, full_text=False) -> str:
    L = []
    lang = res["lang"]
    L.append(f"Question [{lang}]: {res['question']}")
    top1 = res["top1_dense_cosine"]
    L.append(f"mode={res['mode']} top_k={res['top_k']} frameworks={res['frameworks'] or 'all'} "
             f"include_amending={res['include_amending']} top1_dense_cosine="
             f"{'n/a' if top1 is None else format(top1, '.2f')}")
    if not res["gate"]["passed"]:
        L.append("")
        L.append(no_match_line(res))
        if lang == "FR":
            L.append(NO_MATCH_FR + " (" + no_match_line(res).split("(", 1)[1])
        if res["hits_hidden"]:
            L.append("(hits hidden; use --show-anyway to list them)")
    if not res["hits_hidden"]:
        if res["empco_theme"]:
            L += ["", EMPCO_NOTE[lang]]
        for r in res["hits"]:
            L += ["", "-" * 78,
                  f"#{r['rank']}  {r['parent_id']}  [{r['framework'].upper()}]  {r['label']}"
                  + (f" - {r['title']}" if r["title"] else ""),
                  f"dense_cosine={r['dense_cosine']:.3f}  amending={'yes' if r['is_amending'] else 'no'}",
                  render_hit_text(r, full_text)]
        if res["date_pass_hits"]:
            L += ["", "=" * 78, "EmpCo application/transposition dates (second pass, amending text included):"]
            for r in res["date_pass_hits"]:
                L += ["", "-" * 78,
                      f"#{r['rank']}  {r['parent_id']}  [{r['framework'].upper()}]  {r['label']}"
                      + (f" - {r['title']}" if r["title"] else ""),
                      f"dense_cosine={r['dense_cosine']:.3f}  amending={'yes' if r['is_amending'] else 'no'}",
                      render_hit_text(r, full_text)]
    L += ["", "-" * 78, f"{LABELS[lang]['disclaimer']}: {DISCLAIMER[lang]}"]
    return "\n".join(L)


def _emit(res: dict, a) -> None:
    if a.json:
        out = {k: v for k, v in res.items() if k != "hits"} | {
            "hits": [] if res["hits_hidden"] else [{k: v for k, v in h.items() if k not in ("chunk_texts", "matched_text")}
                                                   for h in res["hits"]]}
        out["date_pass_hits"] = [] if res["hits_hidden"] else [
            {k: v for k, v in h.items() if k not in ("chunk_texts", "matched_text")} for h in res["date_pass_hits"]]
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(format_result(res, full_text=a.full_text))


def main(argv=None, retriever=None, cfg: GenConfig | None = None) -> int:
    ap = argparse.ArgumentParser(prog="generation.retrieve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--lang", required=True, choices=["EN", "FR"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    ap.add_argument("--frameworks", default=None, help="comma list of ppwr,ucpd,empco")
    ap.add_argument("--include-amending", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--full-text", action="store_true")
    ap.add_argument("--show-anyway", action="store_true")
    ap.add_argument("--repl", action="store_true")
    a = ap.parse_args(argv)
    if not a.question and not a.repl:
        ap.error("give a question or --repl")
    fw = None
    if a.frameworks:
        fw = [x.strip().lower() for x in a.frameworks.split(",") if x.strip()]
        bad = [x for x in fw if x not in FRAMEWORKS]
        if bad:
            ap.error(f"unknown framework(s) {bad}; choose from {list(FRAMEWORKS)}")
    cfg = cfg or GenConfig()
    if retriever is None:
        from .cli import default_retriever
        retriever = default_retriever()

    def one(q: str, lang: str) -> None:
        res = run_query(q, lang, retriever, cfg, top_k=a.top_k, mode=a.mode, frameworks=fw,
                        include_amending=a.include_amending, full_text=a.full_text, show_anyway=a.show_anyway)
        _emit(res, a)

    lang = a.lang
    if a.question:
        one(a.question, lang)
    if a.repl:
        print(f"[repl] language {lang}. Type a question; ':lang EN|FR' switches language; ':q' or Ctrl-D quits.",
              file=sys.stderr)
        while True:
            try:
                line = input("? ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in (":q", ":quit"):
                break
            if line.startswith(":lang"):
                v = line.split()[-1].upper()
                if v in ("EN", "FR"):
                    lang = v
                else:
                    print("language must be EN or FR", file=sys.stderr)
                continue
            one(line, lang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
