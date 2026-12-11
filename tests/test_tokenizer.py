"""Tests for the BM25 tokenizer: punctuation must not stop words from matching."""
from rank_bm25 import BM25Okapi

from src.retrieval.retriever import HybridRetriever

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


# ---------- Saved BM25 index from the old tokenizer ----------

import pickle
import types

from src.retrieval.retriever import BM25_FORMAT


def retriever_with_saved_index(tmp_path, saved, chunks_in_chroma):
    path = tmp_path / "bm25_index.pkl"
    with open(path, "wb") as f:
        pickle.dump(saved, f)
    r = HybridRetriever.__new__(HybridRetriever)
    r.bm25_index_path = str(path)
    r.vectorstore = types.SimpleNamespace(get=lambda include=None: {"ids": list(range(chunks_in_chroma))})
    r._build_bm25 = lambda: ("rebuilt", "rebuilt")
    return r


def test_old_format_index_is_rebuilt(tmp_path):
    # Before BM25_FORMAT, the file held a plain (chunks, bm25) tuple
    r = retriever_with_saved_index(tmp_path, ([{"text": "a"}], "old-bm25"), chunks_in_chroma=1)
    assert r._load_or_create_bm25() == ("rebuilt", "rebuilt")


def test_current_format_index_is_loaded(tmp_path):
    saved = {"format": BM25_FORMAT, "chunks": [{"text": "a"}], "bm25": "saved-bm25"}
    r = retriever_with_saved_index(tmp_path, saved, chunks_in_chroma=1)
    assert r._load_or_create_bm25() == ([{"text": "a"}], "saved-bm25")


def test_index_with_wrong_chunk_count_is_rebuilt(tmp_path):
    saved = {"format": BM25_FORMAT, "chunks": [{"text": "a"}], "bm25": "saved-bm25"}
    r = retriever_with_saved_index(tmp_path, saved, chunks_in_chroma=5)
    assert r._load_or_create_bm25() == ("rebuilt", "rebuilt")
