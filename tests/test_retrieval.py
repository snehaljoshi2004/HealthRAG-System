"""Tests for hybrid search (RRF), reranking and adding documents.

A small fake retriever stands in for ChromaDB, BM25 and the cross-encoder,
so these run in seconds without loading any models.
"""
import types

import numpy as np
from langchain.schema import Document

from src.retrieval.retriever import HybridRetriever

TEXTS = {"A": "alpha", "B": "bravo", "C": "charlie", "D": "delta"}


def make_retriever(bm25_scores=(1.0, 0.0, 3.0, 2.0)):
    """Fake index of 4 chunks. Vector search returns A, B, C (in that order).
    BM25 scores give the order C, D, A; B has no matching words."""
    r = HybridRetriever.__new__(HybridRetriever)  # skip __init__ (no models)
    r.vectorstore = types.SimpleNamespace(
        similarity_search_with_score=lambda q, k: [
            (Document(page_content=TEXTS[x], metadata={"source_file": x}), 0.1) for x in "ABC"
        ][:k]
    )
    r.chunks = [{"text": TEXTS[x], "metadata": {"source_file": x}} for x in "ABCD"]
    r.bm25 = types.SimpleNamespace(get_scores=lambda tokens: np.array(bm25_scores))
    # Cross-encoder prefers D, then B, then A, then C
    prefs = {"alpha": -2.0, "bravo": 1.0, "charlie": -5.0, "delta": 4.0}
    r.cross_encoder = types.SimpleNamespace(
        predict=lambda pairs, show_progress_bar=False: [prefs[text] for _, text in pairs]
    )
    r.use_reranker = False
    return r


def names(candidates):
    return [c["document"].metadata["source_file"] for c in candidates]


def test_rrf_ranks_chunks_found_by_both_searches_first():
    candidates = make_retriever().hybrid_search("question", k=3)
    # A and C are in both lists, B and D in only one
    assert set(names(candidates)[:2]) == {"A", "C"}
    assert set(names(candidates)[2:]) == {"B", "D"}


def test_rrf_records_rank_in_each_list():
    candidates = {c["document"].metadata["source_file"]: c
                  for c in make_retriever().hybrid_search("question", k=3)}
    assert (candidates["A"]["vector_rank"], candidates["A"]["bm25_rank"]) == (1, 3)
    assert (candidates["B"]["vector_rank"], candidates["B"]["bm25_rank"]) == (2, None)
    assert (candidates["D"]["vector_rank"], candidates["D"]["bm25_rank"]) == (None, 2)


def test_rrf_score_formula():
    candidates = {c["document"].metadata["source_file"]: c
                  for c in make_retriever().hybrid_search("question", k=3)}
    assert candidates["A"]["rrf_score"] == 1 / (60 + 1) + 1 / (60 + 3)
    assert candidates["D"]["rrf_score"] == 1 / (60 + 2)


def test_bm25_chunks_with_zero_score_are_not_candidates():
    # Only C matches any query word
    candidates = make_retriever(bm25_scores=(0.0, 0.0, 3.0, 0.0)).hybrid_search("question", k=3)
    assert "D" not in names(candidates)


def test_rerank_orders_by_cross_encoder_only():
    r = make_retriever()
    results = r.rerank("question", r.hybrid_search("question", k=3), top_k=3)
    assert [doc.metadata["source_file"] for doc, _ in results] == ["D", "B", "A"]


def test_rerank_scores_are_between_0_and_1():
    r = make_retriever()
    for _, score in r.rerank("question", r.hybrid_search("question", k=3), top_k=4):
        assert 0 < score < 1


def test_retrieve_without_reranker_uses_rrf_order():
    results = make_retriever().retrieve("question", k=2, use_reranker=False)
    assert {doc.metadata["source_file"] for doc, _ in results} == {"A", "C"}


def test_without_reranker_the_score_is_the_match_score_that_ordered_them():
    results = make_retriever().retrieve("question", k=4)          # reranker off by default
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)                 # never disagrees with the order
    by_name = {doc.metadata["source_file"]: score for doc, score in results}
    assert by_name["A"] > 0.5 and by_name["C"] > 0.5              # found by both searches
    assert by_name["B"] <= 0.5 and by_name["D"] <= 0.5            # found by one search only
    best = make_retriever()
    assert best.match_score({"rrf_score": 2 / 61}) == 1.0          # first in both searches


def test_reranker_is_used_when_turned_on():
    r = make_retriever()
    r.use_reranker = True
    assert [doc.metadata["source_file"] for doc, _ in r.retrieve("question", k=3)] == ["D", "B", "A"]


def test_add_documents_skips_chunks_already_indexed():
    r = make_retriever()
    added = []
    r.vectorstore.add_documents = lambda docs: added.extend(docs)
    r._build_bm25 = lambda: (r.chunks + [{"text": d.page_content, "metadata": {}} for d in added], r.bm25)

    new = r.add_documents([Document(page_content="alpha"), Document(page_content="echo"),
                           Document(page_content="echo")])
    assert new == 1                       # "alpha" exists, second "echo" is a repeat
    assert [d.page_content for d in added] == ["echo"]
    assert len(r.chunks) == 5             # BM25 rebuilt to include the new chunk
