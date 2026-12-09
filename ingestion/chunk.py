"""Step 3: split parsed legal records into retrieval chunks.

Input : data/parsed/<fw>/<LANG>.json
Output: data/chunks/<fw>/<LANG>.jsonl and data/chunks/manifest.json

Design rules
- A record (recital / article / annex) that fits in MAX_TOKENS is ONE chunk.
- Longer records are split along legal structure (paragraph > point > table row),
  never mid-sentence. Splits are PLANNED ONCE per record using max(EN, FR) token
  sizes and applied to both languages, so EN and FR chunk ids are identical.
- Every chunk carries a header (framework, article/annex label, title) in
  `embed_text` for retrieval; `text` is the raw body for display/citation.
- parent_article_id is the record's own id (match key for evaluation).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
PARSED = ROOT / "data" / "parsed"
OUT = ROOT / "data" / "chunks"

FRAMEWORKS = ["ppwr", "ucpd", "empco"]
LANGS = ["EN", "FR"]
EXPECTED = {
    "ppwr": {"recital": 188, "article": 71, "annex": 13},
    "ucpd": {"recital": 25, "article": 22, "annex": 2},
    "empco": {"recital": 42, "article": 6, "annex": 1},
}

# --- chunk parameters (echoed into manifest) ---
ENCODING = "cl100k_base"   # stand-in for the future embedding model's tokenizer
MAX_TOKENS = 700           # records/groups up to this size stay in one chunk
HARD_CAP = 1000            # no chunk may exceed this (embed_text, incl. header)
MIN_TAIL = 80              # a trailing chunk smaller than this is merged back if it fits
PARAMS = {
    "encoding": ENCODING, "max_tokens": MAX_TOKENS, "hard_cap": HARD_CAP,
    "min_tail_tokens": MIN_TAIL, "overlap_tokens": 0,
    "split_order": ["paragraph", "point", "table_row"],
    "split_plan": "computed on max(EN,FR) token sizes, applied to both languages",
}

ENC = tiktoken.get_encoding(ENCODING)


def ntok(s: str) -> int:
    return len(ENC.encode(s))


# ---------------------------------------------------------------- atoms
class Node:
    """Structural tree node. `own` = text of this node itself (per language)."""
    def __init__(self, path, kind):
        self.path = path
        self.kind = kind
        self.own = ""
        self.rows = None        # table rows
        self.children = []


def build_tree(record):
    """Return list of top-level Nodes for the record's paragraphs tree."""
    def mk(n, parent_path, idx, dup):
        kind = n.get("kind")
        if kind == "table":
            key = f"t{idx}"
        elif n.get("key"):
            key = str(n["key"])
            if key in dup:
                key = f"{key}#{idx}"   # repeated sibling key (e.g. dash bullets)
        else:
            key = f"p{idx}"
        path = f"{parent_path}/{key}" if parent_path else key
        node = Node(path, kind)
        if kind == "table":
            node.rows = [" | ".join(str(c) for c in row) for row in n.get("rows", [])]
        else:
            node.own = n.get("text", "") or ""
        kids = n.get("children", []) or []
        kd = dups(kids)
        for i, c in enumerate(kids):
            node.children.append(mk(c, path, i, kd))
        return node

    def dups(lst):
        cnt = Counter(str(x["key"]) for x in lst if x.get("key") and x.get("kind") != "table")
        return {k for k, v in cnt.items() if v > 1}
    top = record.get("paragraphs", []) or []
    td = dups(top)
    return [mk(n, "", i, td) for i, n in enumerate(top)]


def flatten_text(node):
    parts = []
    if node.rows is not None:
        parts += node.rows
    elif node.own:
        parts.append(node.own)
    for c in node.children:
        parts.append(flatten_text(c))
    return "\n".join(p for p in parts if p)


def index_nodes(nodes, out=None):
    out = {} if out is None else out
    for n in nodes:
        out[n.path] = n
        index_nodes(n.children, out)
    return out



HEADING = re.compile(r"^(part|partie|table|tableau|section)\s+[A-Za-z0-9]+\.?$|^[A-Z]\.\s", re.I)


def segment(nodes, coarse=False):
    """Language-neutral segmentation for records whose EN/FR nesting differs.
    Depth-first linearisation; anchors are heading-like 'p' nodes, keyed points and
    tables. Unanchored 'p' fragments (e.g. 'or', ';') attach to the previous anchor.
    Returns [(signature, [Node])] where each Node contributes its OWN text only."""
    lin = []

    def dfs(ns):
        for n in ns:
            lin.append(n)
            dfs(n.children)
    dfs(nodes)
    segs = []
    for n in lin:
        if n.kind == "table":
            anchor = "T"
        elif n.kind == "p" and HEADING.match(n.own.strip()):
            anchor = "H"
        elif n.kind == "point" and n.own.strip() and (
                not coarse or re.fullmatch(r"\d+[a-z]?", n.path.split("/")[-1].split("#")[0])) \
                and n.path.split("/")[-1].split("#")[0][:1] != "p" and not re.fullmatch(r"p\d+", n.path.split("/")[-1]):
            anchor = "K:" + n.path.split("/")[-1].split("#")[0]
        else:
            anchor = None
        if anchor or not segs:
            segs.append([anchor or "S", [n]])
        else:
            segs[-1][1].append(n)
    return [(a, ns) for a, ns in segs]


def seg_node(i, nodes):
    node = Node(f"s{i}", "segment")
    node.own = "\n".join(
        "\n".join(n.rows) if n.rows is not None else n.own for n in nodes if n.rows is not None or n.own)
    return node

# A unit is a leaf piece: (path, text, header_text|None)
# Plan items: ("node", path) or ("head", path) or ("row", path, j)

def size_of(path, kind, trees, j=None):
    """max token size across languages for a plan item."""
    best = 0
    for t in trees.values():
        n = t.get(path)
        if n is None:
            continue
        if kind == "node":
            best = max(best, ntok(flatten_text(n)))
        elif kind == "head":
            best = max(best, ntok(n.own))
        elif kind == "row":
            if n.rows and j < len(n.rows):
                best = max(best, ntok(n.rows[j]))
    return best


def plan_record(top_paths, idx_by_lang, children_of, expandable, header_tokens):
    """Return list of chunks; each chunk is a list of atoms (path, kind, j)."""
    budget = MAX_TOKENS - header_tokens
    chunks = []

    def sz(path, kind, j=None):
        return size_of(path, kind, idx_by_lang, j)

    def expand(path):
        """Yield atoms for a node that is too big: head, then child nodes (each as 'node')."""
        n0 = next(t[path] for t in idx_by_lang.values() if path in t)
        items = []
        if n0.rows is not None:
            ncommon = min(len(t[path].rows) for t in idx_by_lang.values() if path in t)
            for j in range(ncommon):
                items.append((path, "row", j))
        else:
            if any(t[path].own for t in idx_by_lang.values() if path in t):
                items.append((path, "head", None))
        for c in children_of[path]:
            items.append((c, "node", None))
        return items

    def pack(items, depth_flush=True):
        cur, cur_sz = [], 0

        def flush():
            nonlocal cur, cur_sz
            if cur:
                chunks.append(cur)
            cur, cur_sz = [], 0

        for it in items:
            p, kind, j = it
            s = sz(p, kind, j)
            if kind == "node" and s > budget and p in expandable:
                flush()
                pack(expand(p))
                flush()
                continue
            if cur and cur_sz + s > budget:
                flush()
            cur.append(it)
            cur_sz += s
        flush()

    # group-level packing: tiny trailing chunk merge handled after
    before = len(chunks)
    pack([(p, "node", None) for p in top_paths])
    # merge small tail chunks into the previous chunk if they fit
    merged = []
    for ch in chunks[before:]:
        s = sum(sz(*a) for a in ch)
        if merged and s < MIN_TAIL:
            ps = sum(sz(*a) for a in merged[-1])
            if ps + s <= budget:
                merged[-1] = merged[-1] + ch
                continue
        merged.append(ch)
    return merged


ROWCOMMON = {}


def render_atoms(atoms, idx):
    """Render plan atoms to text for one language. Repeat table header row when a
    table is split mid-way."""
    lines = []
    last_table_row = {}
    for path, kind, j in atoms:
        n = idx[path]
        if kind == "node":
            lines.append(flatten_text(n))
        elif kind == "head":
            lines.append(n.own)
        elif kind == "row":
            if j > 0 and path not in last_table_row and not any(
                    a[0] == path and a[2] == 0 for a in atoms):
                lines.append(n.rows[0])      # repeat header row
            last_table_row[path] = j
            ncommon = min(len(n.rows), ROWCOMMON.get(path, len(n.rows)))
            lines.append("\n".join(n.rows[j:]) if j == ncommon - 1 else n.rows[j])
    return "\n".join(l for l in lines if l)


def atom_label(atoms):
    def lab(a):
        p, kind, j = a
        return p if kind != "row" else f"{p}r{j}"
    f, l = lab(atoms[0]), lab(atoms[-1])
    return f if f == l else f"{f}..{l}"


# ---------------------------------------------------------------- chunking
def header_for(rec, fw):
    fwu = fw.upper()
    t = rec["type"]
    if t == "recital":
        h = f"{fwu} Recital {rec['number']}"
    else:
        h = f"{fwu} {rec.get('number_label') or rec['number']}"
        if rec.get("title"):
            h += f" - {rec['title']}"
    return h


def build_chunks(fw, records_by_lang):
    """records_by_lang: {lang: [records]}. Returns {lang: [chunk dicts]}, warnings."""
    warnings = []
    out = {lang: [] for lang in records_by_lang}
    ids = [r["id"] for r in next(iter(records_by_lang.values()))]
    by_id = {lang: {r["id"]: r for r in recs} for lang, recs in records_by_lang.items()}

    for rid in ids:
        recs = {lang: by_id[lang].get(rid) for lang in records_by_lang}
        if any(v is None for v in recs.values()):
            warnings.append(f"{rid}: missing in one language")
            continue
        base = next(iter(recs.values()))
        headers = {l: header_for(r, fw) for l, r in recs.items()}
        htok = max(ntok(h + "\n") for h in headers.values())

        def emit(lang, sub_id, body, idx, n, split_flag, label):
            r = recs[lang]
            embed = headers[lang] + "\n" + body
            cid = rid if sub_id is None else f"{rid}#{sub_id}"
            out[lang].append({
                "chunk_id": cid,
                "framework": fw,
                "lang": lang,
                "celex": r.get("celex"),
                "source_file": r.get("source_file"),
                "record_id": rid,
                "parent_article_id": rid,
                "part": r["type"],
                "number": r.get("number"),
                "number_label": r.get("number_label"),
                "title": r.get("title"),
                "chapter": r.get("chapter"),
                "section": r.get("section"),
                "chunk_index": idx,
                "chunk_count": n,
                "split": split_flag,
                "sub_path": label,
                "text": body,
                "embed_text": embed,
                "token_count": ntok(embed),
                "is_amending": bool(r.get("is_amending", False)),
                "amends": r.get("amends", []) or [],
                "corrigendum_markers": r.get("corrigendum_markers"),
            })

        trees = {l: build_tree(r) for l, r in recs.items()}
        has_tree = any(trees.values())
        total = {l: ntok(headers[l] + "\n" + r["text"]) for l, r in recs.items()}

        if not has_tree or max(total.values()) <= MAX_TOKENS:
            if has_tree is False and max(total.values()) > HARD_CAP:
                warnings.append(f"{rid}: no paragraph tree and {max(total.values())} tokens; kept whole")
            for lang, r in recs.items():
                emit(lang, None, r["text"], 0, 1, False, None)
            continue

        def uniq_equal(lists):
            first = lists[0]
            return all(l == first for l in lists) and len(first) == len(set(first))

        langs = list(recs)
        tops = [[n.path for n in trees[l]] for l in langs]
        mode = "tree"
        if not uniq_equal(tops):
            mode = "segments"
            chosen = None
            for coarse in (False, True):
                segs = {l: segment(trees[l], coarse) for l in langs}
                sigs = [[sg[0] for sg in segs[l]] for l in langs]
                if all(x == sigs[0] for x in sigs):
                    chosen = (segs, coarse)
                    break
            if chosen:
                segs, coarse = chosen
                trees = {l: [seg_node(i, sg[1]) for i, sg in enumerate(segs[l])] for l in langs}
                warnings.append(f"{rid}: FR/EN paragraph trees differ in nesting; split on "
                                f"{len(segs[langs[0]])} language-neutral {'coarse ' if coarse else ''}anchored segments")
            else:
                mode = "atomic"
                trees = {l: [seg_node(0, trees[l])] for l in langs}
                warnings.append(f"{rid}: trees and anchors differ across languages; record kept as one chunk "
                                f"({max(total.values())} tokens)")
        idxs = {l: index_nodes(t) for l, t in trees.items()}
        children_of = defaultdict(list)
        expandable = set()

        def walk(nodes_by_lang):
            first = nodes_by_lang[langs[0]]
            for n0 in first:
                same = [t[n0.path] for t in (idxs[l] for l in langs) if n0.path in t]
                ch = [[c.path for c in x.children] for x in same]
                ok_children = len(same) == len(langs) and uniq_equal(ch) if ch and ch[0] else True
                rows_ok = True
                if ok_children and rows_ok and (n0.children or n0.rows is not None):
                    children_of[n0.path] = [c.path for c in n0.children]
                    expandable.add(n0.path)
                    walk({l: idxs[l][n0.path].children for l in langs})
                elif not ok_children:
                    warnings.append(f"{rid}: children of {n0.path} differ across languages; kept atomic")
        walk(trees)
        top = [n.path for n in trees[langs[0]]]
        ROWCOMMON.clear()
        for pth in expandable:
            if idxs[langs[0]][pth].rows is not None:
                ROWCOMMON[pth] = min(len(idxs[l][pth].rows) for l in langs)
                if len({len(idxs[l][pth].rows) for l in langs}) > 1:
                    warnings.append(f"{rid}: table {pth} row counts differ across languages "
                                    f"({[len(idxs[l][pth].rows) for l in langs]}); extra rows attached to last row chunk")
        plan = plan_record(top, idxs, children_of, expandable, htok)
        n = len(plan)
        labels = [atom_label(ch) for ch in plan]
        if len(set(labels)) != len(labels):
            labels = [f"{lab}~{i}" for i, lab in enumerate(labels)]
        for lang in recs:
            for i, (ch, lab) in enumerate(zip(plan, labels)):
                body = render_atoms(ch, idxs[lang])
                emit(lang, lab, body, i, n, n > 1, lab)
    return out, warnings


# ---------------------------------------------------------------- checks
def norm(s):
    return re.sub(r"\s+", "", s)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"params": PARAMS, "files": {}, "checks": [], "warnings": [],
                "amending_chunks": [], "amending_unflagged_warning": []}
    all_chunks = {}
    checks = manifest["checks"]

    def chk(name, ok, detail=""):
        checks.append({"name": name, "status": "pass" if ok else "FAIL", "detail": detail})

    for fw in FRAMEWORKS:
        recs = {}
        for lang in LANGS:
            d = json.load(open(PARSED / fw / f"{lang}.json", encoding="utf-8"))
            recs[lang] = d["records"]
        chunks, warns = build_chunks(fw, recs)
        manifest["warnings"] += [f"[{fw}] {w}" for w in warns]
        for lang in LANGS:
            all_chunks[(fw, lang)] = chunks[lang]
            (OUT / fw).mkdir(parents=True, exist_ok=True)
            with open(OUT / fw / f"{lang}.jsonl", "w", encoding="utf-8") as f:
                for c in chunks[lang]:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")

            # --- per-file stats
            cs = chunks[lang]
            toks = sorted(c["token_count"] for c in cs)
            parts = Counter(c["part"] for c in cs)

            def pct(p):
                return toks[min(len(toks) - 1, int(len(toks) * p))]
            manifest["files"][f"{fw}/{lang}"] = {
                "chunks": len(cs), "by_part": dict(parts),
                "split_records": len({c["record_id"] for c in cs if c["split"]}),
                "tokens": {"min": toks[0], "p50": pct(.5), "p90": pct(.9),
                           "p99": pct(.99), "max": toks[-1], "mean": round(sum(toks) / len(toks), 1)},
            }

            # --- checks
            rid_by_type = Counter(r["type"] for r in recs[lang])
            chk(f"record counts {fw}/{lang} == {EXPECTED[fw]}",
                dict(rid_by_type) == EXPECTED[fw], str(dict(rid_by_type)))
            real_ids = {r["id"] for r in recs[lang]}
            bad = [c["chunk_id"] for c in cs
                   if not c["parent_article_id"] or c["parent_article_id"] not in real_ids]
            chk(f"parent_article_id non-null and resolves [{fw}/{lang}]", not bad, str(bad[:5]))
            keys = [(c["chunk_id"], c["lang"]) for c in cs]
            chk(f"no duplicate (chunk_id,lang) [{fw}/{lang}]", len(keys) == len(set(keys)))
            over = [c["chunk_id"] for c in cs if c["token_count"] > HARD_CAP]
            chk(f"hard cap {HARD_CAP} respected [{fw}/{lang}]", not over, str(over))
            # coverage: every record's text recoverable from its chunks
            byrec = defaultdict(list)
            for c in cs:
                byrec[c["record_id"]].append(c)
            miss = []
            for r in recs[lang]:
                joined = norm("".join(c["text"] for c in byrec[r["id"]]))
                src = norm(r["text"])
                if len(byrec[r["id"]]) == 1 and not byrec[r["id"]][0]["split"]:
                    ok = joined == src
                else:
                    # table header rows may be repeated; require all source chars present
                    # by checking each source line appears in the joined chunk text
                    ok = all(norm(line) in joined for line in r["text"].split("\n") if line.strip())
                    ok = ok and len(joined) >= len(src)
                if not ok:
                    miss.append(r["id"])
            chk(f"coverage: all record text present in chunks [{fw}/{lang}]", not miss, str(miss[:8]))
            # record chunk order sanity
            for rid, lst in byrec.items():
                if [c["chunk_index"] for c in lst] != list(range(len(lst))):
                    chk(f"chunk_index ordered {rid}", False)

        en = {c["chunk_id"] for c in chunks["EN"]}
        fr = {c["chunk_id"] for c in chunks["FR"]}
        chk(f"EN/FR chunk-id set equality [{fw}]", en == fr,
            f"EN-only={sorted(en - fr)[:5]} FR-only={sorted(fr - en)[:5]}")

        # amending
        for lang in LANGS:
            for c in chunks[lang]:
                if c["is_amending"] and lang == "EN":
                    manifest["amending_chunks"].append(
                        {"chunk_id": c["chunk_id"], "amends": c["amends"]})
    # UCPD articles 14-16 warning
    ucpd_en = {c["record_id"]: c for c in all_chunks[("ucpd", "EN")]}
    unflagged = [f"ucpd:article:{n}" for n in (14, 15, 16)
                 if f"ucpd:article:{n}" in ucpd_en and not ucpd_en[f"ucpd:article:{n}"]["is_amending"]]
    manifest["amending_unflagged_warning"] = {
        "ids": unflagged,
        "note": "UCPD articles 14-16 amend other directives but parser did not flag is_amending; "
                "flags left as-is (parser output is authoritative)."}

    # largest / smallest (EN, all frameworks)
    flat = [c for (fw, lang), cs in all_chunks.items() if lang == "EN" for c in cs]
    flat.sort(key=lambda c: c["token_count"])
    manifest["smallest_10_en"] = [{"chunk_id": c["chunk_id"], "tokens": c["token_count"]} for c in flat[:10]]
    manifest["largest_10_en"] = [{"chunk_id": c["chunk_id"], "tokens": c["token_count"]} for c in flat[-10:][::-1]]

    manifest["check_summary"] = dict(Counter(c["status"] for c in checks))
    with open(OUT / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"check_summary": manifest["check_summary"],
                      "failed": [c for c in checks if c["status"] != "pass"],
                      "warnings": manifest["warnings"]}, ensure_ascii=False, indent=1))
    return 0 if all(c["status"] == "pass" for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
