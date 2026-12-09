from pathlib import Path

from generation.answer import FixtureRetriever, HitLike
from generation.config import GenConfig
from generation.context import build_context, load_parents

FIX = Path(__file__).parent / "fixtures" / "retrieval_fixtures.json"


def _hit(rank, pid, cid, n=1):
    return HitLike(rank=rank, parent_id=pid, chunk_id=cid, framework=pid.split(":")[0], n_chunks_matched=n)


def test_whole_article_with_all_subchunks():
    cfg = GenConfig()
    ctx = build_context([_hit(1, "ucpd:article:6", "ucpd:article:6#1")], cfg, "EN")
    b = ctx.blocks[0]
    parents = load_parents("EN", cfg.chunks_dir)
    assert len(b.chunk_ids) == len(parents["ucpd:article:6"]) > 1
    assert b.kind == "article" and not b.amending and b.title == "Misleading actions"


def test_annex_one_match_gives_matched_plus_neighbour_with_points():
    ctx = build_context([_hit(1, "ucpd:annex:I", "ucpd:annex:I#7..14")], GenConfig(), "EN")
    b = ctx.blocks[0]
    assert b.partial and b.chunk_ids == ["ucpd:annex:I#7..14", "ucpd:annex:I#15..23c"]
    assert b.points == "7..14 + 15..23c"
    assert "points=7..14 + 15..23c" in b.label(1)


def test_annex_last_chunk_uses_previous_neighbour():
    ctx = build_context([_hit(1, "ucpd:annex:I", "ucpd:annex:I#28..31")], GenConfig(), "EN")
    assert ctx.blocks[0].chunk_ids == ["ucpd:annex:I#23d..27", "ucpd:annex:I#28..31"]


def test_annex_two_matches_gives_whole_annex():
    ctx = build_context([_hit(1, "ucpd:annex:I", "ucpd:annex:I#7..14", n=2)], GenConfig(), "EN")
    b = ctx.blocks[0]
    assert len(b.chunk_ids) == 5 and not b.partial and b.points == "all"


def test_budget_drops_lowest_rank_first_and_logs():
    cfg = GenConfig()
    cfg.context_token_budget = 1200
    ids = ["ucpd:article:6", "ucpd:article:7", "ucpd:article:5", "ucpd:article:2"]
    ctx = build_context([_hit(i + 1, p, f"{p}#1") for i, p in enumerate(ids)], cfg, "EN")
    assert ctx.est_tokens <= 1200 or len(ctx.blocks) == 1
    assert ctx.dropped, "something must have been dropped"
    assert ctx.dropped[0]["parent_id"] == "ucpd:article:2"      # lowest rank first
    assert ctx.blocks[0].parent_id == "ucpd:article:6"           # top-1 never dropped


def test_date_pass_labelled_and_deduped():
    R = FixtureRetriever(FIX)
    q = [k for k in R.data if k.startswith("EN|From what date")][0].split("|", 1)[1]
    p = R.search(q, "EN", top_k=5, frameworks=None, include_amending=False)
    d = R.search(q, "EN", top_k=2, frameworks=["empco"], include_amending=True)
    ctx = build_context(p.hits, GenConfig(), "EN", d.hits)
    ids = [b.parent_id for b in ctx.blocks]
    assert len(ids) == len(set(ids))
    assert "empco:article:4" in ids


def test_labels_carry_required_fields():
    ctx = build_context([_hit(1, "ppwr:article:12", "ppwr:article:12#1")], GenConfig(), "EN")
    lab = ctx.blocks[0].label(1)
    for part in ("kind=article", "framework=ppwr", "amending=no", "parent_id=ppwr:article:12", "chunk_id=", "title="):
        assert part in lab


def test_new_date_pass_hit_gets_label_and_is_dropped_after_rank_2():
    cfg = GenConfig()
    extra = _hit(1, "empco:article:1", "empco:article:1#p0/2..p0/4")
    ctx = build_context([_hit(1, "ucpd:article:6", "ucpd:article:6#1"), _hit(2, "ucpd:article:7", "ucpd:article:7#1")],
                        cfg, "EN", [extra])
    assert [b.parent_id for b in ctx.blocks][1] == "empco:article:1"      # right after top-1
    assert "pass=EmpCo, amending" in ctx.blocks[1].label(2) and ctx.blocks[1].amending
    cfg.context_token_budget = 1
    small = build_context([_hit(1, "ucpd:article:6", "ucpd:article:6#1"), _hit(2, "ucpd:article:7", "ucpd:article:7#1")],
                          cfg, "EN", [extra])
    assert [d["parent_id"] for d in small.dropped] == ["ucpd:article:7", "empco:article:1"]
