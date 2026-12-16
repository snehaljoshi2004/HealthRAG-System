"""Search: hybrid search and rank fusion, the BM25 tokenizer, and the embedding model setting."""
from langchain.schema import Document
from rank_bm25 import BM25Okapi
import numpy as np
import pytest
import types
from app.retrieval.retriever import (DEFAULT_EMBEDDING_MODEL, LEGACY_EMBEDDING_MODEL, check_index_model, index_model,
                                     write_index_model)
from app.retrieval.retriever import HybridRetriever


# ============================================================================
# Tests for hybrid search (RRF), reranking and adding documents
# A small fake retriever stands in for ChromaDB, BM25 and the cross-encoder,
# so these run in seconds without loading any models.
# ============================================================================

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
    assert candidates["A"]["rrf_score"] == 1 / (HybridRetriever.RRF_K + 1) + 1 / (HybridRetriever.RRF_K + 3)
    assert candidates["D"]["rrf_score"] == 1 / (HybridRetriever.RRF_K + 2)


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
    assert best.match_score({"rrf_score": 2 / (best.RRF_K + 1)}) == 1.0          # first in both searches


def test_reranker_is_used_when_turned_on():
    r = make_retriever()
    r.use_reranker = True
    assert [doc.metadata["source_file"] for doc, _ in r.retrieve("question", k=3)] == ["D", "B", "A"]


def test_add_documents_skips_chunks_already_indexed():
    r = make_retriever()
    added = []
    r.vectorstore.get = lambda **kwargs: {}
    r.vectorstore.add_documents = lambda docs: added.extend(docs)
    r._build_bm25 = lambda: (r.chunks + [{"text": d.page_content, "metadata": {}} for d in added], r.bm25)

    new = r.add_documents([Document(page_content="alpha"), Document(page_content="echo"),
                           Document(page_content="echo")])
    assert new == 1                       # "alpha" exists, second "echo" is a repeat
    assert [d.page_content for d in added] == ["echo"]
    assert len(r.chunks) == 5             # BM25 rebuilt to include the new chunk


# ============================================================================
# Tests for the BM25 tokenizer: punctuation must not stop words from matching
# ============================================================================

tokenize = HybridRetriever._tokenize.__get__(HybridRetriever.__new__(HybridRetriever))


def test_question_mark_is_not_part_of_the_word():
    assert tokenize("Symptoms of ALS?") == ["symptoms", "als"]


def test_brackets_commas_and_full_stops_are_removed():
    assert tokenize("sclerosis (ALS), disease.") == ["sclerosis", "als", "disease"]


def test_stopwords_and_single_characters_are_dropped():
    # "A." is an answer option; "what", "is", "the", "of" match almost every chunk
    assert tokenize("What is the cause of ALS? A. genetics") == ["cause", "als", "genetics"]


def test_numbers_and_medical_terms_are_kept():
    # Known trade-off: single digits (the "2" in "type 2") are dropped with single letters
    assert tokenize("HbA1c of 48 in type 2 diabetes") == ["hba1c", "48", "type", "diabetes"]


def test_bm25_matches_word_next_to_punctuation():
    # At least 3 documents: with only 2, BM25 gives every word an IDF of 0
    docs = ["Amyotrophic lateral sclerosis (ALS) affects motor neurons.",
            "Diabetes is diagnosed with HbA1c.",
            "Lyme disease can cause facial palsy.",
            "Heart failure is treated with sacubitril."]
    bm25 = BM25Okapi([tokenize(d) for d in docs])
    scores = bm25.get_scores(tokenize("What is ALS?"))
    assert scores[0] > scores[1]


def test_search_can_leave_out_uploads():
    # The "Include uploaded documents" checkbox on the question page did nothing until December 2026
    r = make_retriever()
    r.chunks[2]["metadata"] = {"source_file": "C", "uploaded": True}
    asked = {}
    vector = r.vectorstore.similarity_search_with_score
    def search(query, k, filter=None):
        asked["filter"] = filter
        return [(d, s) for d, s in vector(query, k=k) if filter is None or d.metadata["source_file"] != "C"]
    r.vectorstore.similarity_search_with_score = search
    def found(**kwargs):
        return {doc.metadata["source_file"] for doc, _ in r.retrieve("question", k=4, **kwargs)}
    assert "C" in found() and asked["filter"] is None
    assert "C" not in found(include_uploads=False)
    assert asked["filter"] == {"uploaded": {"$ne": True}}


# ============================================================================
# The index must be searched with the model that built it: a mismatch gives
# meaningless results without any error, so the app refuses to start instead.
# ============================================================================

def test_no_index_yet(tmp_path):
    assert index_model(str(tmp_path / "chroma_db")) is None
    check_index_model(str(tmp_path / "chroma_db"), "BAAI/bge-small-en-v1.5")      # nothing to compare


def test_index_from_before_the_record_was_biobert(tmp_path):
    folder = tmp_path / "chroma_db"
    folder.mkdir()
    assert index_model(str(folder)) == LEGACY_EMBEDDING_MODEL
    check_index_model(str(folder), LEGACY_EMBEDDING_MODEL)
    with pytest.raises(RuntimeError, match="doesn't say which model built it.*pritamdeka"):
        check_index_model(str(folder), DEFAULT_EMBEDDING_MODEL)       # the new default needs a rebuild


def test_recorded_model_must_match(tmp_path):
    folder = str(tmp_path / "chroma_db")
    write_index_model(folder, "BAAI/bge-small-en-v1.5")
    assert index_model(folder) == "BAAI/bge-small-en-v1.5"
    check_index_model(folder, "BAAI/bge-small-en-v1.5")
    with pytest.raises(RuntimeError, match="python -m app.ingestion.ingestion"):
        check_index_model(folder, LEGACY_EMBEDDING_MODEL)


def test_index_built_by_an_older_version_must_be_rebuilt(tmp_path):
    # Otherwise the app would go on searching the pictures that ingestion now leaves out
    (tmp_path / "embedding_model.txt").write_text("BAAI/bge-small-en-v1.5", encoding="utf-8")
    assert index_model(str(tmp_path)) == "BAAI/bge-small-en-v1.5"
    with pytest.raises(RuntimeError, match="another version of the app.*python -m app.ingestion.ingestion"):
        check_index_model(str(tmp_path), "BAAI/bge-small-en-v1.5")


def test_starting_without_an_index_creates_nothing(tmp_path):
    # ChromaDB creates a missing folder, and the next start then took it for an old BioBERT index
    folder = tmp_path / "chroma_db"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No index found"):
            HybridRetriever(persist_directory=str(folder), embeddings=object())
    assert not folder.exists()


def test_question_instruction_is_off_unless_set(monkeypatch):
    # off by default: measured, it made no difference (Dec 15, compare_embeddings)
    from app.retrieval.retriever import BGE_INSTRUCTION, query_instruction
    monkeypatch.delenv("EMBEDDING_QUERY_INSTRUCTION", raising=False)
    assert query_instruction("BAAI/bge-small-en-v1.5") == ""
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", BGE_INSTRUCTION)
    assert query_instruction("BAAI/bge-small-en-v1.5") == BGE_INSTRUCTION
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", "none")
    assert query_instruction("BAAI/bge-small-en-v1.5") == ""


def test_comparison_runs_are_merged_not_overwritten(tmp_path, monkeypatch):
    # A run with --only used to erase the results of the other models (Dec 15)
    import json
    from app.evaluation import compare_embeddings
    monkeypatch.setattr(compare_embeddings, "OUT_DIR", tmp_path)
    first = [{"label": "BioBERT", "model": "x", "modes": {}}, {"label": "bge-small", "model": "y", "modes": {"v": 1}}]
    compare_embeddings.save_results(first, 5, 80)
    compare_embeddings.save_results([{"label": "bge-small", "model": "y", "modes": {"v": 2}}], 5, 80)
    saved = json.loads((tmp_path / "embedding_comparison.json").read_text())["results"]
    assert [r["label"] for r in saved] == ["BioBERT", "bge-small"]
    assert saved[1]["modes"] == {"v": 2}


def test_question_during_an_upload_sees_matching_chunks_and_index():
    # An upload replaces the chunk list and the BM25 index. A question between the two failed (Dec 16)
    import threading
    r = make_retriever()
    texts = [c["text"] for c in r.chunks]
    r._build_bm25 = lambda: ([{"text": t, "metadata": {}} for t in texts], BM25Okapi([t.split() for t in texts]))
    r.vectorstore.add_documents = lambda docs: texts.extend(d.page_content for d in docs)
    r.vectorstore.delete = lambda ids: texts.__delitem__(slice(4, None))
    r.vectorstore.get = lambda **kwargs: {"ids": texts[4:], "metadatas": [{"source": "u"}] * len(texts[4:])}
    errors, done = [], threading.Event()
    def ask():
        while not done.is_set():
            try:
                r.hybrid_search("question word7", k=50)
            except Exception as e:
                errors.append(repr(e))
    threads = [threading.Thread(target=ask, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    for _ in range(60):
        assert r.add_documents([Document(page_content=f"question word{i}") for i in range(30)]) == 30
        assert r.remove_uploaded_file("u") == 30
    done.set()
    for t in threads:
        t.join()
    assert errors == []


def test_big_upload_is_added_and_removed_in_batches():
    r = make_retriever()
    sizes = []
    def limited(items):
        sizes.append(len(items))
        assert len(items) <= 5461, "ChromaDB's limit"
    r.vectorstore.add_documents = limited
    r.vectorstore.delete = lambda ids: limited(ids)
    r.vectorstore.get = lambda **kwargs: {"ids": list(range(6000)), "metadatas": [{"source": "big"}] * 6000}
    r._build_bm25 = lambda: (r.chunks, r.bm25)
    assert r.add_documents([Document(page_content=f"text {i}") for i in range(6000)]) == 6000
    assert r.remove_uploaded_file("big") == 6000
    assert sum(sizes) == 12000


def test_index_rebuilt_while_the_app_is_running(monkeypatch):
    # "python -m app.ingestion.ingestion" replaces the index; the running app then failed on
    # every question until it was restarted (Dec 16)
    from chromadb.errors import NotFoundError
    from app.retrieval import retriever as module
    r, new = make_retriever(), make_retriever()
    r.persist_directory, r.embedding_model, r.embeddings = "folder", "model", None
    def gone(*args, **kwargs):
        raise NotFoundError("Collection does not exist")
    r.vectorstore = types.SimpleNamespace(similarity_search_with_score=gone, get=gone)
    monkeypatch.setattr(module, "check_index_model", lambda *a: None)
    monkeypatch.setattr(module, "Chroma", lambda **kwargs: new.vectorstore)
    r._build_bm25 = lambda: (new.chunks, new.bm25)
    r.chunks = []
    assert len(r.retrieve("question", k=3)) == 3
    assert r.chunks is new.chunks


def test_own_report_is_the_one_that_fits_the_question():
    r = HybridRetriever.__new__(HybridRetriever)
    report = {"uploaded": True, "lab_summary": True}
    texts = [("diabetes textbook", {}), ("summary ferritin tibc", report), ("summary sodium potassium", report), ("my notes sodium", {"uploaded": True})]
    r.chunks = [{"text": t, "metadata": m} for t, m in texts]
    r.bm25 = BM25Okapi([t.split() for t, _ in texts])
    assert r.own_results("What is my ferritin?").page_content == "summary ferritin tibc"
    assert r.own_results("Am I diabetic?").page_content == "summary sodium potassium"       # the newest
    r.chunks = r.chunks[:1]
    r.bm25 = BM25Okapi([["diabetes"]])
    assert r.own_results("Am I diabetic?") is None


def test_best_passage_of_one_search_beats_the_last_one_of_both():
    # With the usual constant of 60 it was the other way round, and Hit@5 fell from 96% to 89% (Dec 16)
    k = HybridRetriever.RRF_K
    assert 1 / (k + 1) > 2 / (k + 20)
