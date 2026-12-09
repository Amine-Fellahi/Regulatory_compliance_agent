"""Parse raw EUR-Lex HTML (data/raw) into structured JSON (data/parsed).

Output: data/parsed/<framework>/<LANG>.json (one per framework and language)
        data/parsed/parse_report.json (counts, checks, warnings, anomalies)

Two HTML dialects are handled:
  * OJ "original" files   (classes oj-*, eli-subdivision ids rct_N / art_N / anx_X)
  * "consolidated" files  (classes norm, grid-list, no-parag, modref, ...)

Records are counted by id anchors (rct_N, art_N, anx_X), never by title classes.
Output is deterministic (sorted keys, stable record order, no timestamps).

Run:  .venv/bin/python ingestion/parse.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml
from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "frameworks.yaml"
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.json"
OUT = ROOT / "data" / "parsed"

# Only EmpCo amending articles/annex are flagged (user decision). Other frameworks'
# amending articles (e.g. UCPD 14-16) are reported as warnings, not flagged.
AMENDING_FRAMEWORKS = {"empco"}

EXPECTED_COUNTS = {
    "ppwr": {"recital": 188, "article": 71, "annex": 13},
    "ucpd": {"recital": 25, "article": 22, "annex": 2},
    "empco": {"recital": 42, "article": 6, "annex": 1},
}
UCPD_ANNEX_I_TOP_LEVEL_POINTS = 47

SKIP_CLASSES = {"modref", "arrow", "footnote", "oj-note"}
SKIP_TAGS = {"hr", "script", "style"}
INLINE_TAGS = {"span", "a", "em", "i", "b", "strong", "sub", "sup", "small", "u", "br"}
BLOCK_TAGS = {"p", "div", "table", "tr", "td", "th", "ul", "ol", "li"}
CHAPTER_NUM_CLASSES = {"oj-ti-section-1", "title-division-1"}
CHAPTER_TITLE_CLASSES = {"oj-ti-section-2", "title-division-2"}

ORDINAL_SUFFIX = {
    "bis": "a", "ter": "b", "quater": "c", "quinquies": "d", "sexies": "e",
    "septies": "f", "octies": "g", "nonies": "h", "novies": "h", "decies": "i",
    "undecies": "j", "duodecies": "k", "terdecies": "l", "quaterdecies": "m",
    "quindecies": "n",
}
ORD_RE = "|".join(sorted(ORDINAL_SUFFIX, key=len, reverse=True))

ART_ID = re.compile(r"^art_[0-9]+[a-z]*$")
RCT_ID = re.compile(r"^rct_([0-9]+)$")
ANX_ID = re.compile(r"^anx_([0-9A-Za-z]+)$")
PARA_DIV_ID = re.compile(r"^\d{3}\.\d{3}$")
CHAPTER_ID = re.compile(r"^cpt_[^.]+$")
SECTION_ID = re.compile(r"^cpt_[^.]+\.sct_[^.]+$")
LEADING_PARA_LABEL = re.compile(r"^(\d+[a-z]*\.)(?:\s+|$)")
INSTRUMENT_REF = re.compile(r"(\d{4})/(\d{1,4})/(?:EC|EU|CE|UE|EEC|CEE)")
AMEND_WORD = re.compile(r"amend|modifi", re.I)


# --------------------------------------------------------------------------- text helpers

def norm(text: str) -> str:
    text = text.replace("\xa0", " ").replace("­", "").replace("​", "")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*\x00", "", text)  # drop note refs together with the space before them
    text = re.sub(r"[▼►]\s?[A-Z]\d*(?=\s|$)", " ", text)  # consolidation markers (►C1, ▼B)
    text = text.replace("◄", " ")  # end-of-corrigendum marker
    text = re.sub(r"\s*\(\s*\)", "", text)  # empty parens left after dropping note refs
    return text.strip()


def classes(tag) -> set:
    return set(tag.get("class") or []) if isinstance(tag, Tag) else set()


def is_skipped(tag: Tag) -> bool:
    return tag.name in SKIP_TAGS or bool(classes(tag) & SKIP_CLASSES)


def is_noteref(tag: Tag) -> bool:
    return tag.name == "a" and (tag.get("href") or "").startswith("#")


def itext(node) -> str:
    """Inline text of a node, dropping footnote refs, modref/arrow markers and notes."""
    if isinstance(node, (Comment, Doctype)):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if is_noteref(node):
        return "\x00"
    if is_skipped(node):
        return ""
    if node.name == "br":
        return " "
    inner = "".join(itext(c) for c in node.children)
    return f" {inner} " if node.name in BLOCK_TAGS else inner


def label_key(label: str | None) -> str | None:
    """Language-neutral key for a label: strips punctuation, maps FR bis/ter/... to a/b/..."""
    if not label:
        return None
    s = label.lower()
    s = re.sub(r"[‘’“”«»'\"().\[\]]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    m = re.fullmatch(rf"(.*?)\s*({ORD_RE})", s)
    if m and m.group(1):
        s = m.group(1) + ORDINAL_SUFFIX[m.group(2)]
    return s.replace(" ", "") or None


# --------------------------------------------------------------------------- node model

def make_node(kind, text, label=None, children=None, rows=None):
    n = {"kind": kind, "text": text}
    if label:
        n["label"] = label
        n["key"] = label_key(label)
    if children:
        n["children"] = children
    if rows:
        n["rows"] = rows
    return n


def make_item(kind, label, content):
    """Merge a label with the first plain paragraph of its content."""
    content = [c for c in content if c["text"] or c.get("children")]
    first = content[0] if content else None
    if first and ((first["kind"] == "p" and not first.get("children"))
                  or (first["kind"] == "point" and not first.get("label"))):
        head = first["text"]
        text = f"{label} {head}" if label else head
        rest = list(first.get("children", [])) + content[1:]
    else:
        text = label or ""
        rest = content
    return make_node(kind, text, label=label, children=rest)


ORPHAN_LABEL = re.compile(r"^(?:\(?\d+[a-z]*[.)]?|\(?[a-z]{1,3}\)|[A-Z]\.)$")


def merge_orphan_labels(nodes):
    """A bare label paragraph ("1.") followed by a text paragraph becomes one labelled point."""
    out, i = [], 0
    while i < len(nodes):
        n = nodes[i]
        if (n["kind"] == "p" and not n.get("children") and ORPHAN_LABEL.match(n["text"])
                and i + 1 < len(nodes) and nodes[i + 1]["kind"] in ("p", "point")
                and not nodes[i + 1].get("label")):
            nxt = nodes[i + 1]
            m = make_node("point", f"{n['text']} {nxt['text']}", label=n["text"],
                          children=nxt.get("children"))
            out.append(m)
            i += 2
            continue
        out.append(n)
        i += 1
    for n in out:
        if n.get("children"):
            n["children"] = merge_orphan_labels(n["children"])
    return out


PLAIN_LABEL = re.compile(r"^(\d{1,2}[.)]|[a-z]\)|\(?[ivx]{1,4}\))\s+\S")


def label_plain_paragraphs(nodes):
    """Annexes: a plain paragraph that starts with a list label ("1. text") becomes a labelled point."""
    for n in nodes:
        if n["kind"] == "p" and not n.get("label"):
            m = PLAIN_LABEL.match(n["text"])
            if m:
                n["kind"] = "point"
                n["label"] = m.group(1)
                n["key"] = label_key(m.group(1))
        if n.get("children"):
            label_plain_paragraphs(n["children"])
    return nodes


def flatten(node, lines=None):
    if lines is None:
        lines = []
    if node["text"]:
        lines.append(node["text"])
    for c in node.get("children", []):
        flatten(c, lines)
    return lines


def flatten_all(nodes):
    lines = []
    for n in nodes:
        flatten(n, lines)
    return "\n".join(lines)


def count_nodes(nodes):
    return sum(1 + count_nodes(n.get("children", [])) for n in nodes)


# --------------------------------------------------------------------------- walking

def walk(parent: Tag, exclude=(), start=0) -> list:
    blocks, run = [], []

    def flush():
        t = norm("".join(run))
        run.clear()
        if t:
            blocks.append(make_node("p", t))

    for ch in list(parent.children)[start:]:
        if any(ch is e for e in exclude) or isinstance(ch, (Comment, Doctype)):
            continue
        if isinstance(ch, NavigableString):
            run.append(str(ch))
            continue
        if is_noteref(ch):
            run.append("\x00")
            continue
        if is_skipped(ch):
            continue
        if ch.name in INLINE_TAGS:
            run.append(itext(ch))
            continue
        flush()
        if ch.name == "p":
            t = norm(itext(ch))
            if t:
                blocks.append(make_node("p", t))
        elif ch.name == "table":
            blocks.extend(table_blocks(ch))
        elif ch.name == "div":
            blocks.extend(div_blocks(ch))
        else:
            blocks.extend(walk(ch))
    flush()
    return blocks


def div_blocks(div: Tag) -> list:
    cls = classes(div)
    if "grid-container" in cls:
        col1 = div.find("div", class_="grid-list-column-1", recursive=False)
        col2 = div.find("div", class_="grid-list-column-2", recursive=False)
        label = norm(itext(col1)) if col1 else ""
        content = walk(col2) if col2 else []
        return [make_item("point", label or None, content)]
    span = next((c for c in div.children if isinstance(c, Tag) and c.name == "span"
                 and "no-parag" in classes(c)), None)
    if span is not None:
        label = norm(itext(span)) or None
        return [make_item("para", label, walk(div, exclude=(span,)))]
    if PARA_DIV_ID.match(div.get("id") or ""):
        content = walk(div)
        label = None
        if content and content[0]["kind"] == "p":
            m = LEADING_PARA_LABEL.match(content[0]["text"])
            if m:
                label = m.group(1)
        node = make_node("para", content[0]["text"] if content else "", label=label,
                         children=content[1:])
        return [node]
    if "list" in cls:
        return [make_item("point", None, walk(div))]
    return walk(div)


def is_data_table(table: Tag) -> bool:
    if "oj-table" in classes(table) or table.get("border") == "1":
        return True
    for p in table.find_all("p"):
        if any(c.startswith(("tbl-", "oj-tbl-")) for c in classes(p)):
            return True
    return False


def table_rows(table: Tag):
    for ch in table.children:
        if isinstance(ch, Tag):
            if ch.name == "tr":
                yield ch
            elif ch.name in ("tbody", "thead", "tfoot"):
                for tr in ch.children:
                    if isinstance(tr, Tag) and tr.name == "tr":
                        yield tr


def table_blocks(table: Tag) -> list:
    if is_data_table(table):
        rows = []
        for tr in table_rows(table):
            cells = [c for c in tr.children if isinstance(c, Tag) and c.name in ("td", "th")]
            row = [norm(" ".join(flatten_all([n]) for n in walk(c))) for c in cells]
            if any(row):
                rows.append(row)
        if not rows:
            return []
        text = "\n".join(" | ".join(r) for r in rows)
        return [make_node("table", text, rows=rows)]
    out = []
    for tr in table_rows(table):
        cells = [c for c in tr.children if isinstance(c, Tag) and c.name in ("td", "th")]
        if not cells:
            continue
        content = walk(cells[-1])
        if len(cells) == 1:
            out.extend(content)
            continue
        label = norm(" ".join(itext(c) for c in cells[:-1])) or None
        if label or content:
            out.append(make_item("point", label, content))
    return out


# --------------------------------------------------------------------------- record builders

def first_class_text(container: Tag, wanted: set):
    """Text of the first direct (or eli-title-wrapped) child p with a wanted class."""
    for ch in container.children:
        if not isinstance(ch, Tag):
            continue
        if ch.name == "p" and classes(ch) & wanted:
            return norm(itext(ch))
        if ch.name == "div" and "eli-title" in classes(ch):
            for p in ch.find_all("p"):
                if classes(p) & wanted:
                    return norm(itext(p))
    return None


def heading_meta(container: Tag | None):
    if container is None:
        return None
    return {
        "id": container.get("id"),
        "number": first_class_text(container, CHAPTER_NUM_CLASSES),
        "title": first_class_text(container, CHAPTER_TITLE_CLASSES),
    }


def find_ancestor(tag: Tag, pattern):
    for p in tag.parents:
        if isinstance(p, Tag) and p.get("id") and pattern.match(p["id"]):
            return p
    return None


def extract_refs(text: str) -> list:
    refs = []
    for y, n in INSTRUMENT_REF.findall(text or ""):
        celex = f"3{y}L{int(n):04d}"
        if celex not in refs:
            refs.append(celex)
    return refs


def attach_points(nodes, attach: bool):
    """Articles only. Normalises the two dialects to the same nesting:
    OJ keeps continuation sub-paragraphs and points inside the numbered paragraph,
    consolidated files emit them as siblings. Here, sub-paragraphs following a numbered
    paragraph become its children, and labelled points become children of the preceding
    lead (last sub-paragraph if present, else the paragraph/lead itself)."""
    if not attach:
        return nodes
    out = []
    for n in nodes:
        if out:
            prev = out[-1]
            if n["kind"] == "point" and prev["kind"] in ("p", "para"):
                kids = prev.get("children")
                tgt = kids[-1] if prev["kind"] == "para" and kids and kids[-1]["kind"] == "p" else prev
                tgt.setdefault("children", []).append(n)
                continue
            if n["kind"] == "p" and prev["kind"] == "para":
                prev.setdefault("children", []).append(n)
                continue
        out.append(n)
    for n in out:
        if n["kind"] == "para" and n.get("children"):
            inner = []
            for c in n["children"]:
                if c["kind"] == "point" and inner and inner[-1]["kind"] == "p":
                    inner[-1].setdefault("children", []).append(c)
                else:
                    inner.append(c)
            n["children"] = inner
    return out


def build_recital(div: Tag, ctx):
    num = RCT_ID.match(div["id"]).group(1)
    nodes = walk(div)
    text = flatten_all(nodes)
    if nodes and nodes[0].get("label") and re.fullmatch(r"\(\d+\)", nodes[0]["label"]):
        # recital number lives in `number`; drop the "(N)" prefix from the text
        lab = nodes[0]["label"]
        text = text[len(lab):].lstrip() if text.startswith(lab) else text
    return {
        **ctx,
        "id": f"{ctx['framework']}:recital:{num}",
        "type": "recital",
        "number": num,
        "title": None,
        "text": text,
    }


def build_article(div: Tag, ctx):
    loc = div["id"][len("art_"):]
    num_p = next((c for c in div.children if isinstance(c, Tag) and c.name == "p"), None)
    title_div = next((c for c in div.children if isinstance(c, Tag)
                      and "eli-title" in classes(c)), None)
    number_label = norm(itext(num_p)) if num_p is not None else None
    title = norm(itext(title_div)) if title_div is not None else None
    paragraphs = attach_points(merge_orphan_labels(walk(div, exclude=(num_p, title_div))),
                               attach=True)
    chapter = heading_meta(find_ancestor(div, CHAPTER_ID))
    section = heading_meta(find_ancestor(div, SECTION_ID))
    amends, is_amending = [], False
    if ctx["framework"] in AMENDING_FRAMEWORKS:
        amends = extract_refs(title or "")
        is_amending = bool(amends) and bool(AMEND_WORD.search(title or ""))
        if not is_amending:
            amends = []
    return {
        **ctx,
        "id": f"{ctx['framework']}:article:{loc}",
        "type": "article",
        "number": loc,
        "number_label": number_label,
        "title": title,
        "chapter": chapter,
        "section": section,
        "paragraphs": paragraphs,
        "text": flatten_all(paragraphs),
        "is_amending": is_amending,
        "amends": amends,
    }


def build_annex(div: Tag, ctx):
    loc = ANX_ID.match(div["id"]).group(1)
    kids = [c for c in div.children if isinstance(c, Tag)]
    number_label, title_parts, body_start = None, [], 0
    num_classes = {"oj-doc-ti", "title-annex-1"}
    title_classes = {"oj-doc-ti", "title-annex-2"}
    # skip leading empty/separator elements
    i = 0
    while i < len(kids) and not (kids[i].name == "p" and classes(kids[i]) & num_classes):
        i += 1
    if i < len(kids):
        number_label = norm(itext(kids[i]))
        j = i + 1
        while j < len(kids) and kids[j].name == "p" and classes(kids[j]) & title_classes \
                and "title-annex-1" not in classes(kids[j]):
            title_parts.append(norm(itext(kids[j])))
            j += 1
        body_start = j
    paragraphs = label_plain_paragraphs(
        merge_orphan_labels(walk(div, exclude=tuple(kids[:body_start]))))
    title = " ".join(t for t in title_parts if t) or None
    amends, is_amending = [], False
    if ctx["framework"] in AMENDING_FRAMEWORKS:
        head = next((p["text"] for p in paragraphs if p["kind"] == "p"), "")
        amends = extract_refs(head)
        is_amending = bool(amends) and bool(AMEND_WORD.search(head))
        if not is_amending:
            amends = []
    return {
        **ctx,
        "id": f"{ctx['framework']}:annex:{loc}",
        "type": "annex",
        "number": loc,
        "number_label": number_label,
        "title": title,
        "paragraphs": paragraphs,
        "text": flatten_all(paragraphs),
        "is_amending": is_amending,
        "amends": amends,
    }


# --------------------------------------------------------------------------- sources

def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_sources(cfg, manifest):
    """Group documents by (framework, lang, effective celex) and union their take lists."""
    out = {}
    for fw in cfg["frameworks"]:
        for lang in cfg["languages"]:
            groups = {}
            for doc in fw["documents"]:
                ov = (doc.get("lang_overrides") or {}).get(lang, {})
                celex = ov.get("celex", doc["celex"])
                take = ov.get("take", doc["take"])
                groups.setdefault(celex, set()).update(take)
            srcs = []
            for celex in sorted(groups):
                entries = [m for m in manifest if m["framework"] == fw["id"]
                           and m["celex"] == celex and m["lang"] == lang and m.get("file")]
                if not entries:
                    raise SystemExit(f"manifest has no entry for {fw['id']} {celex} {lang}")
                files = {e["file"] for e in entries}
                shas = {e["sha256"] for e in entries}
                if len(files) != 1 or len(shas) != 1:
                    raise SystemExit(f"inconsistent manifest entries for {fw['id']} {celex} {lang}")
                srcs.append({
                    "celex": celex,
                    "file": entries[0]["file"],
                    "manifest_sha256": entries[0]["sha256"],
                    "take": sorted(groups[celex]),
                })
            out[(fw["id"], lang)] = srcs
    return out


def parse_source(framework, lang, src):
    path = ROOT / src["file"]
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    ctx_base = {"framework": framework, "lang": lang, "celex": src["celex"],
                "source_file": src["file"]}
    records = []
    take = set(src["take"])
    if "recitals" in take:
        divs = [d for d in soup.find_all(True, id=RCT_ID)]
        divs.sort(key=lambda d: int(RCT_ID.match(d["id"]).group(1)))
        records += [build_recital(d, ctx_base) for d in divs]
    if "articles" in take:
        records += [build_article(d, ctx_base) for d in soup.find_all(True, id=ART_ID)]
    if "annexes" in take:
        records += [build_annex(d, ctx_base) for d in soup.find_all(True, id=ANX_ID)]
    # corrigendum markers (title like "32025R0040R(01)") -> owning article / annex
    markers = {}
    for a in soup.find_all("a", title=re.compile(r"R\(\d+\)")):
        owner = a.find_parent(id=ART_ID) or a.find_parent(id=ANX_ID)
        if owner is None:
            owner = a.find_previous(id=ART_ID)
        if owner is not None:
            code = re.search(r"R\(\d+\)", a["title"]).group(0)
            markers.setdefault(owner["id"], set()).add(code)
    for r in records:
        loc = ("art_" if r["type"] == "article" else "anx_") + str(r["number"])
        if r["type"] != "recital" and loc in markers:
            r["corrigendum_markers"] = sorted(markers[loc])
    return records


# --------------------------------------------------------------------------- checks

LEFTOVER = [
    ("modref/arrow marker", re.compile(r"[▼►◄]")),
    ("empty parentheses", re.compile(r"\(\s*\)")),
    ("OJ quoted-note ref", re.compile(r"\(\*\d+\)")),
    ("modref code", re.compile(r"(?:^|\s)[▼►][A-Z]\d*")),
]


def label_keys(nodes, out=None):
    """Document-order list of language-neutral label keys (dash bullets ignored)."""
    out = [] if out is None else out
    for n in nodes:
        if n.get("key") and n["key"] != "—":
            out.append(n["key"])
        label_keys(n.get("children", []), out)
    return out


def top_level_points(rec):
    return [n for n in rec.get("paragraphs", []) if n["kind"] == "point" and n.get("label")]


def run_checks(parsed, sources, report):
    checks, warnings, anomalies = [], [], []

    def add(name, ok, detail=""):
        checks.append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

    # 1. sha256 equals manifest
    for (fw, lang), srcs in sorted(sources.items()):
        for s in srcs:
            actual = sha256_of(ROOT / s["file"])
            add(f"sha256 matches manifest [{fw} {lang} {s['celex']}]",
                actual == s["manifest_sha256"], s["file"])

    # 2. counts
    for (fw, lang), recs in sorted(parsed.items()):
        c = {t: sum(1 for r in recs if r["type"] == t) for t in ("recital", "article", "annex")}
        exp = EXPECTED_COUNTS[fw]
        add(f"counts [{fw} {lang}]", c == exp, f"got {c}, expected {exp}")

    # 3. duplicate ids, empty text
    for (fw, lang), recs in sorted(parsed.items()):
        ids = [r["id"] for r in recs]
        add(f"unique ids [{fw} {lang}]", len(ids) == len(set(ids)))
        empties = [r["id"] for r in recs if not r["text"].strip()]
        add(f"no empty text [{fw} {lang}]", not empties, ", ".join(empties))
        if empties:
            anomalies.append({"kind": "empty_text", "framework": fw, "lang": lang, "ids": empties})

    # 4. EN/FR id sets identical
    for fw in EXPECTED_COUNTS:
        en = {r["id"] for r in parsed[(fw, "EN")]}
        fr = {r["id"] for r in parsed[(fw, "FR")]}
        add(f"EN/FR id sets identical [{fw}]", en == fr,
            f"only EN: {sorted(en - fr)}; only FR: {sorted(fr - en)}")

    # 5. UCPD Annex I top-level points
    for lang in ("EN", "FR"):
        a1 = next((r for r in parsed[("ucpd", lang)] if r["id"] == "ucpd:annex:I"), None)
        n = len(top_level_points(a1)) if a1 else -1
        add(f"UCPD Annex I top-level points [{lang}]", n == UCPD_ANNEX_I_TOP_LEVEL_POINTS,
            f"got {n}, expected {UCPD_ANNEX_I_TOP_LEVEL_POINTS}")
    ka = [n["key"] for n in top_level_points(next(r for r in parsed[("ucpd", "EN")]
                                                    if r["id"] == "ucpd:annex:I"))]
    kf = [n["key"] for n in top_level_points(next(r for r in parsed[("ucpd", "FR")]
                                                    if r["id"] == "ucpd:annex:I"))]
    add("UCPD Annex I point keys aligned EN/FR (bis/ter mapped)", ka == kf,
        "" if ka == kf else f"EN {ka} vs FR {kf}")

    # 6. leftover markers
    for (fw, lang), recs in sorted(parsed.items()):
        bad = []
        for r in recs:
            for label, rx in LEFTOVER:
                if rx.search(r["text"]):
                    bad.append(f"{r['id']}: {label}")
        add(f"no leftover footnote/modref/arrow chars [{fw} {lang}]", not bad, "; ".join(bad[:10]))

    # 7. structural EN/FR divergence (warnings)
    for fw in EXPECTED_COUNTS:
        fr = {r["id"]: r for r in parsed[(fw, "FR")]}
        for r in parsed[(fw, "EN")]:
            o = fr.get(r["id"])
            if not o or r["type"] == "recital":
                continue
            a = label_keys(r["paragraphs"])
            b = label_keys(o["paragraphs"])
            if a != b:
                warnings.append({
                    "kind": "en_fr_label_sequence_divergence", "id": r["id"],
                    "en_label_keys": a, "fr_label_keys": b, "note": "review",
                })

    for (fw, lang), recs in sorted(parsed.items()):
        for r in recs:
            if r.get("corrigendum_markers"):
                warnings.append({
                    "kind": "corrigendum_in_consolidated_source", "id": r["id"], "lang": lang,
                    "markers": r["corrigendum_markers"],
                    "note": ("consolidated text contains corrigendum-modified passages; the "
                             "other language may come from the uncorrected original "
                             "(PPWR art_29 EN/FR divergence accepted by user decision)"),
                })

    # 8. other warnings / anomalies
    for (fw, lang), recs in sorted(parsed.items()):
        for r in recs:
            if r["type"] in ("article", "annex") and not r.get("title"):
                anomalies.append({"kind": "missing_title", "id": r["id"], "lang": lang})
            if r["type"] == "article":
                if fw not in AMENDING_FRAMEWORKS and AMEND_WORD.search(r.get("title") or "") \
                        and extract_refs(r.get("title") or ""):
                    warnings.append({"kind": "amending_article_not_flagged", "id": r["id"],
                                     "lang": lang, "title": r["title"],
                                     "note": "amends other instruments; flagged only for EmpCo "
                                             "per user decision"})
                un = [p["text"][:40] for p in r["paragraphs"]
                      if p["kind"] == "p" and re.match(r"^\d+[a-z]*\.\s", p["text"])]
                if un:
                    anomalies.append({"kind": "unlabelled_numbered_paragraph", "id": r["id"],
                                      "lang": lang, "examples": un[:3]})
            if r["type"] == "recital" and len(r["text"]) < 20:
                anomalies.append({"kind": "very_short_recital", "id": r["id"], "lang": lang})
    return checks, warnings, anomalies


# --------------------------------------------------------------------------- main

def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    sources = resolve_sources(cfg, manifest)

    parsed, files = {}, {}
    for (fw, lang), srcs in sorted(sources.items()):
        recs = []
        for s in srcs:
            recs += parse_source(fw, lang, s)
        order = {"recital": 0, "article": 1, "annex": 2}
        recs.sort(key=lambda r: order[r["type"]])  # stable: keeps document order inside a type
        parsed[(fw, lang)] = recs
        counts = {t: sum(1 for r in recs if r["type"] == t) for t in order}
        out_path = OUT / fw / f"{lang}.json"
        dump(out_path, {
            "framework": fw,
            "lang": lang,
            "sources": [{"celex": s["celex"], "file": s["file"], "sha256": s["manifest_sha256"],
                         "take": s["take"]} for s in srcs],
            "counts": counts,
            "records": recs,
        })
        files[str(out_path.relative_to(ROOT))] = {
            "counts": counts, "sha256": sha256_of(out_path),
        }

    checks, warnings, anomalies = run_checks(parsed, sources, None)
    report = {
        "files": files,
        "sources": {f"{fw}/{lang}": [{k: v for k, v in s.items()} for s in srcs]
                    for (fw, lang), srcs in sorted(sources.items())},
        "checks": checks,
        "summary": {
            "checks_passed": sum(c["status"] == "pass" for c in checks),
            "checks_failed": sum(c["status"] == "fail" for c in checks),
            "warnings": len(warnings),
            "anomalies": len(anomalies),
        },
        "warnings": warnings,
        "anomalies": anomalies,
    }
    dump(OUT / "parse_report.json", report)
    print(json.dumps(report["summary"], indent=2))
    for c in checks:
        if c["status"] == "fail":
            print("FAIL:", c["name"], c["detail"])
    sys.exit(1 if report["summary"]["checks_failed"] else 0)


if __name__ == "__main__":
    main()
