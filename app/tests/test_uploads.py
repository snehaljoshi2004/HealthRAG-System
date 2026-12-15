"""Uploads: reading uploaded files, and listing and removing uploaded documents."""
from app.ingestion.ingestion import HealthcareDocumentIngestor
from app.retrieval.retriever import HybridRetriever


# ============================================================================
# Tests for loading uploaded files: encodings, empty files, names and re-ingestion
# ============================================================================

def ingestor():
    return HealthcareDocumentIngestor.__new__(HealthcareDocumentIngestor)  # no models needed


def test_utf8_file(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("Družinska medicina: naïve café", encoding="utf-8")
    docs = ingestor().load_file(str(path))
    assert docs[0].page_content == "Družinska medicina: naïve café"


def test_windows_encoded_file_is_read(tmp_path):
    # Notepad on Windows often saves in cp1252, which is not valid UTF-8
    path = tmp_path / "notepad.txt"
    path.write_bytes("Café – naïve résumé".encode("cp1252"))
    docs = ingestor().load_file(str(path))
    assert docs[0].page_content == "Café – naïve résumé"


def test_utf8_byte_order_mark_is_removed(tmp_path):
    path = tmp_path / "bom.md"
    path.write_bytes("﻿# Title".encode("utf-8"))
    assert ingestor().load_file(str(path))[0].page_content == "# Title"


def test_empty_file_gives_no_documents(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n  ", encoding="utf-8")
    assert ingestor().load_file(str(path)) == []


def test_uploaded_file_shows_its_original_name_and_is_marked(tmp_path):
    path = tmp_path / "3fa9c1d2e4b5_notes.txt"
    path.write_text("Some text", encoding="utf-8")
    doc = ingestor().load_file(str(path), display_name="notes.txt", uploaded=True)[0]
    assert doc.metadata["source_file"] == "notes.txt"
    assert doc.metadata["source_type"] == "upload"


def test_reingestion_includes_uploaded_files(tmp_path):
    raw, uploads = tmp_path / "raw", tmp_path / "uploads"
    raw.mkdir(); uploads.mkdir()
    (raw / "base.md").write_text("Base document", encoding="utf-8")
    (uploads / "3fa9c1d2e4b5_extra.txt").write_text("Uploaded document", encoding="utf-8")
    docs = ingestor().collect_documents(str(raw), str(uploads))
    names = {d.metadata["source_file"]: d.metadata["source_type"] for d in docs}
    assert names == {"base.md": "markdown", "extra.txt": "upload"}


def test_reingestion_without_uploads_folder(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "base.md").write_text("Base document", encoding="utf-8")
    docs = ingestor().collect_documents(str(raw), str(tmp_path / "does-not-exist"))
    assert [d.metadata["source_file"] for d in docs] == ["base.md"]


# ---------- HTML uploads ----------

def test_html_tags_are_removed(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<html><body><h1>Prenzolite toxicity</h1><p>It causes <b>blue</b> hiccups.</p></body></html>",
                    encoding="utf-8")
    assert ingestor().load_file(str(path))[0].page_content == "Prenzolite toxicity\nIt causes blue hiccups."


def test_html_scripts_styles_and_head_are_skipped(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<html><head><title>T</title><style>p {color: red}</style></head>"
                    "<body><script>alert('x')</script><p>Visible text</p></body></html>", encoding="utf-8")
    assert ingestor().load_file(str(path))[0].page_content == "Visible text"


def test_html_with_no_visible_text_gives_no_documents(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<html><head><script>x()</script></head><body></body></html>", encoding="utf-8")
    assert ingestor().load_file(str(path)) == []


# ============================================================================
# Tests for listing and removing uploaded documents (no models needed)
# ============================================================================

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
