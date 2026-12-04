from app.rag.fusion import fuse, rrf_fuse, tokenize


def C(cid, score=0.5):
    return {"chunk_id": cid, "score": score, "text": cid}


def test_tokenize_keeps_identifiers_drops_stopwords():
    assert tokenize("How do I use max_length in the Query?") == ["max", "length", "query"]
    assert tokenize("") == []


def test_rrf_rewards_agreement():
    s = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert s["a"] == s["b"] and s["a"] > s["c"]
    assert abs(s["c"] - s["d"]) < 1e-12   # both third-ranked in exactly one list
    assert abs(s["a"] - (1 / 61 + 1 / 62)) < 1e-12


def test_fuse_merges_ranks_and_orders():
    vec = [C("v1"), C("both"), C("v3")]
    bm = [C("both"), C("b2"), C("v1")]
    out = fuse(vec, bm, 60)
    ids = [c["chunk_id"] for c in out]
    assert set(ids) == {"v1", "both", "v3", "b2"} and ids[0] in ("both", "v1")
    both = next(c for c in out if c["chunk_id"] == "both")
    assert both["vector_rank"] == 2 and both["bm25_rank"] == 1
    assert next(c for c in out if c["chunk_id"] == "b2")["vector_rank"] is None
    assert all(c["rrf_score"] > 0 for c in out)
    assert ids.index("both") < ids.index("v3")      # appears in both lists -> beats a vector-only low rank
    assert vec[0].get("rrf_score") is None            # inputs are not mutated


def test_fuse_empty_bm25_keeps_vector_order():
    out = fuse([C("a"), C("b")], [], 60)
    assert [c["chunk_id"] for c in out] == ["a", "b"]
