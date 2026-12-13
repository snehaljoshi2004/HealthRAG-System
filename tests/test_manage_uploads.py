"""Tests for listing and removing uploaded documents (no models needed)."""
from src.retrieval.retriever import HybridRetriever


class FakeStore:
    """Stand-in for ChromaDB holding a few chunks with metadata."""
    def __init__(self, chunks):
        self.chunks = dict(chunks)  # id -> metadata
        self.deleted = []

    def get(self, where=None, include=None):
        ids = [i for i, md in self.chunks.items() if all(md.get(k) == v for k, v in (where or {}).items())]
        return {"ids": ids, "metadatas": [self.chunks[i] for i in ids]}

    def delete(self, ids):
        self.deleted.extend(ids)
        for i in ids:
            self.chunks.pop(i)


def make_retriever():
    r = HybridRetriever.__new__(HybridRetriever)
    r.vectorstore = FakeStore({
        # The same file recorded with both kinds of slash (Windows: app vs re-ingestion)
        "c1": {"source": "data\\uploads\\aaa111bbb222_notes.md", "uploaded": True},
        "c2": {"source": "data/uploads\\aaa111bbb222_notes.md", "uploaded": True},
        "c3": {"source": "data/uploads/ccc333ddd444_other.pdf", "uploaded": True},
        "c4": {"source": "data/raw/ALS.md"},  # built-in document, never touched
    })
    r.rebuilt = 0
    def rebuild():
        r.rebuilt += 1
        return ["rebuilt"], "bm25"
    r._build_bm25 = rebuild
    return r


def test_file_name_handles_both_kinds_of_slash():
    assert HybridRetriever._file_name("data\\uploads\\x_a.md") == "x_a.md"
    assert HybridRetriever._file_name("data/uploads\\x_a.md") == "x_a.md"
    assert HybridRetriever._file_name("data/uploads/x_a.md") == "x_a.md"


def test_chunk_counts_per_uploaded_file():
    assert make_retriever().uploaded_chunk_counts() == {"aaa111bbb222_notes.md": 2, "ccc333ddd444_other.pdf": 1}


def test_remove_takes_out_all_chunks_of_that_file_only():
    r = make_retriever()
    assert r.remove_uploaded_file("aaa111bbb222_notes.md") == 2
    assert sorted(r.vectorstore.deleted) == ["c1", "c2"]
    assert set(r.vectorstore.chunks) == {"c3", "c4"}  # other upload and built-in docs kept
    assert r.rebuilt == 1                               # BM25 rebuilt so keyword search forgets it too


def test_removing_unknown_file_changes_nothing():
    r = make_retriever()
    assert r.remove_uploaded_file("nope.md") == 0
    assert r.rebuilt == 0
