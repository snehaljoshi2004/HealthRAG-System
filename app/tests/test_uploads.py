"""Uploads: reading uploaded files, and listing and removing uploaded documents."""
import importlib
import io
import os
import sys
import types

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pypdf import PdfWriter
import pytest
from app import paths
from app.evaluation.lab_reports import REPORTS, write_pdf
from app.ingestion import ingestion
from app.ingestion.ingestion import HealthcareDocumentIngestor
from app.retrieval import retriever as retriever_module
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


# ---------- More file kinds people really upload ----------

def test_utf16_text_file(tmp_path):
    path = tmp_path / "unicode.txt"         # Notepad: Save as > "Unicode"
    path.write_bytes("Hemoglobin low – see doctor".encode("utf-16"))
    assert ingestor().load_file(str(path))[0].page_content == "Hemoglobin low – see doctor"


def test_html_table_cells_stay_apart():
    html = "<table><tr><th>Test</th><th>Result</th></tr><tr><td>Hemoglobin</td><td>10.8</td></tr></table>"
    assert ingestor().html_to_text(html) == "Test Result\nHemoglobin 10.8"


def test_html_without_closing_head_tag():       # valid HTML: </head> may be left out
    assert ingestor().html_to_text("<head><title>T</title><body><p>Visible</p>") == "Visible"


def test_html_text_after_the_last_tag_is_kept():
    assert ingestor().html_to_text("<p>Hello</p>AT&T") == "Hello\nAT&T"


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-128", "AES-256"])
def test_protected_pdfs(tmp_path, algorithm):
    plain, protected = str(tmp_path / "plain.pdf"), str(tmp_path / "protected.pdf")
    write_pdf(plain, REPORTS[0])
    def protect(password):
        writer = PdfWriter(clone_from=plain)
        writer.encrypt(password, "owner", algorithm=algorithm)
        writer.write(protected)
    protect("")             # opens without a password, only editing is blocked
    assert "Hemoglobin" in ingestor().load_file(protected)[0].page_content
    protect("secret")
    with pytest.raises(ValueError, match="protected with a password"):
        ingestor().load_file(protected)


# ============================================================================
# The web app's upload, question and API pages, with a small in-memory index
# ============================================================================

class FakeRetriever:
    """Keeps chunks in a list, with the same rules as the real one: each text is stored once."""
    embeddings = embedding_model = None
    use_reranker = False

    def __init__(self):
        self.stored = []
        self.asked = []

    def add_documents(self, chunks):
        known = {c.page_content for c in self.stored}
        new = [c for c in chunks if c.page_content not in known]
        self.stored += new
        return len(new)

    def uploaded_chunk_counts(self):
        names = [os.path.basename(c.metadata["source"]) for c in self.stored]
        return {name: names.count(name) for name in names}

    def remove_uploaded_file(self, name):
        before = len(self.stored)
        self.stored = [c for c in self.stored if os.path.basename(c.metadata["source"]) != name]
        return before - len(self.stored)

    def retrieve(self, question, k, include_uploads):
        self.asked.append((question, k, include_uploads))
        return []


@pytest.fixture
def web(tmp_path, monkeypatch):
    def simple_ingestor(self, **kwargs):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=40, chunk_overlap=0, separators=["\n"])
        self.num_tokens_from_string = len
    monkeypatch.setattr(paths, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(retriever_module, "HybridRetriever", FakeRetriever)
    monkeypatch.setattr(ingestion.HealthcareDocumentIngestor, "__init__", simple_ingestor)
    monkeypatch.delitem(sys.modules, "app.web.app", raising=False)
    module = importlib.import_module("app.web.app")
    client = module.app.test_client()

    def upload(*files):
        """Upload (name, content) pairs; returns the messages shown."""
        data = {"files[]": [(io.BytesIO(content), name) for name, content in files]}
        assert client.post("/upload", data=data, content_type="multipart/form-data").status_code == 302
        with client.session_transaction() as session:
            return [text for _, text in session.pop("_flashes", [])]
    yield types.SimpleNamespace(client=client, upload=upload, retriever=module.retriever, module=module,
                                files=lambda: sorted(os.listdir(tmp_path / "uploads")))
    sys.modules.pop("app.web.app", None)


@pytest.mark.parametrize("name,shown", [
    ("रिपोर्ट.txt", "रिपोर्ट.txt"), ("मेरी report (1).TXT", "मेरी report (1).txt"), ("血液検査.txt", "血液検査.txt"),
    ("../../etc/passwd.txt", "passwd.txt"), ("C:\\Users\\me\\note.txt", "note.txt"),
    ("a:b?.txt", "a_b_.txt"), (".txt", "document.txt"), ("..txt", "document.txt")])
def test_file_names(web, name, shown):
    assert web.upload((name, b"Some text")) == [f"Added {shown} (1 new chunk)"]
    assert len(web.files()) == 1 and web.files()[0].endswith("_" + shown)


@pytest.mark.parametrize("letter", ["a", "र", "🫀"])
def test_very_long_file_name(web, letter):
    assert web.upload((letter * 250 + ".txt", b"Some text"))[0].startswith("Added")
    assert len(web.files()[0].encode("utf-8")) < 150


def test_same_content_under_two_names_is_kept_once(web):
    messages = web.upload(("a.txt", b"Same text"), ("b.txt", b"Same text"))
    assert messages[1] == "b.txt is already uploaded (as a.txt), nothing new was added"
    assert len(web.files()) == 1


def test_passage_shared_by_two_uploads_survives_removing_one(web):
    web.upload(("one.txt", b"A passage that is in both of the files\nOnly in the first one"),
               ("two.txt", b"A passage that is in both of the files\nOnly in the second one"))
    first = next(name for name in web.files() if name.endswith("one.txt"))
    web.client.post(f"/uploads/{first}/delete")
    texts = [c.page_content.strip() for c in web.retriever.stored]
    assert sorted(texts) == ["A passage that is in both of the files", "Only in the second one"]


def test_file_locked_by_another_program_stays_listed_and_searchable(web, monkeypatch):
    web.upload(("a.txt", b"Some text"))
    def locked(path):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(web.module.os, "remove", locked)
    assert web.client.post(f"/uploads/{web.files()[0]}/delete").status_code == 302
    monkeypatch.undo()
    assert len(web.retriever.stored) == 1


@pytest.mark.parametrize("content", [b"", b"  \n ", b"%PDF-1.4 rubbish"])
def test_unreadable_files_are_not_kept(web, content):
    name = "x.pdf" if content.startswith(b"%PDF") else "x.txt"
    assert web.upload((name, content))[0].startswith(("No text found", "Could not add"))
    assert web.files() == []


@pytest.mark.parametrize("ticked", [True, False])
def test_include_uploads_checkbox(web, ticked):
    page = web.client.get("/").get_data(as_text=True)
    assert 'name="include_uploads" value="1"' in page
    web.client.post("/query", data={"question": "als", "k": "3", **({"include_uploads": "1"} if ticked else {})})
    assert web.client.get("/results").status_code == 200
    assert web.retriever.asked == [("als", 3, ticked)]


@pytest.mark.parametrize("body", ["[1]", '"hi"', "null", "{}", "not json", '{"question": null}',
                                  '{"question": 5}', '{"question": "  "}', '{"question": "\\ud800"}'])
def test_api_refuses_bad_requests(web, body):
    response = web.client.post("/api/query", data=body, content_type="application/json")
    assert response.status_code == 400 and "question" in response.get_json()["error"]


@pytest.mark.parametrize("k,used", [("0", 1), ("-3", 1), ("99", 10), ("null", 5), ('"abc"', 5), ("1e999", 5), ("[]", 5)])
def test_api_survives_any_k(web, k, used):
    response = web.client.post("/api/query", data=f'{{"question": "als \\ud800", "k": {k}}}',
                               content_type="application/json")
    assert response.status_code == 200
    assert web.retriever.asked == [("als", used, True)]


def test_double_click_on_upload_keeps_the_file(web):
    import threading
    for i in range(10):
        content = f"Text number {i}".encode()
        def send():
            web.module.app.test_client().post("/upload", data={"files[]": [(io.BytesIO(content), "a.txt")]},
                                              content_type="multipart/form-data")
        threads = [threading.Thread(target=send) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(web.files()) == len(web.retriever.stored) == i + 1


def test_upload_that_fails_halfway_leaves_nothing_behind(web, monkeypatch):
    def fail(chunks):
        web.retriever.stored += chunks
        raise RuntimeError("disk full")
    monkeypatch.setattr(web.retriever, "add_documents", fail)
    assert web.upload(("a.txt", b"Some text")) == ["Could not add a.txt: disk full"]
    assert web.files() == [] and web.retriever.stored == []


def test_file_deleted_by_hand_can_still_be_removed_or_put_back(web, tmp_path):
    web.upload(("a.txt", b"Some text"))
    name = web.files()[0]
    (tmp_path / "uploads" / name).unlink()
    assert "file deleted, still searched" in web.client.get("/upload").get_data(as_text=True)
    web.upload(("a.txt", b"Some text"))
    assert web.files() == [name]
    (tmp_path / "uploads" / name).unlink()
    web.client.post(f"/uploads/{name}/delete")
    assert web.retriever.stored == []


def test_pages_work_when_the_uploads_folder_was_deleted(web, tmp_path):
    (tmp_path / "uploads").rmdir()
    assert web.client.get("/").status_code == web.client.get("/upload").status_code == 200


def test_other_websites_cannot_send_forms(web):
    for url in ("/upload", "/uploads/x/delete", "/query", "/api/query"):
        assert web.client.post(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert web.client.post(url, headers={"Sec-Fetch-Site": "same-origin"}).status_code != 403


def test_damaged_results_file_does_not_break_the_page(web, tmp_path, monkeypatch):
    (tmp_path / "benchmark_summary.json").write_text('{"k": 5, "mod', encoding="utf-8")
    monkeypatch.setattr(web.module, "RESULTS_DIR", tmp_path)
    page = web.client.get("/evaluate")
    assert page.status_code == 200 and "No benchmark results yet" in page.get_data(as_text=True)


def test_document_text_never_ends_up_inside_a_button(web, monkeypatch):
    # Quotes in a passage ended the Copy button's onclick, and the rest could run as code (Dec 16)
    passage = Document(page_content='He said "x" onmouseover=alert(1) <script>alert(2)</script>', metadata={"source": "u"})
    monkeypatch.setattr(web.retriever, "retrieve", lambda *a, **k: [(passage, 0.9)])
    monkeypatch.setattr(web.module.generator, "generate", lambda *a, **k: {"answer": "A [1]", "cited": [1]})
    web.client.post("/query", data={"question": "q"})
    page = web.client.get("/results").get_data(as_text=True)
    assert page.count("onmouseover") == 1               # only in the passage itself, escaped
    assert "&#34;x&#34; onmouseover=alert(1) &lt;script&gt;" in page


def test_every_page_has_the_tab_icon(web):
    assert 'rel="icon"' in web.client.get("/").get_data(as_text=True)
    icon = web.client.get("/static/favicon.svg")
    assert icon.status_code == 200 and icon.mimetype == "image/svg+xml"


def test_index_being_rebuilt_gives_a_clear_message(web, monkeypatch):
    def not_ready(*args, **kwargs):
        raise retriever_module.IndexNotReady("No documents found.")
    monkeypatch.setattr(web.retriever, "retrieve", not_ready)
    response = web.client.post("/api/query", json={"question": "als"})
    assert response.status_code == 503 and "wait a minute" in response.get_json()["error"]


def test_results_page_shows_the_warning(web, monkeypatch):
    def answer(check):
        monkeypatch.setattr(web.module, "answer_question", lambda *a, **k: {
            "question": "q", "answer": "A is B [1].", "cited": [], "error": None, "used": 0, "model": "m", "sources": [],
            "guarded": None, "check": check})
        return web.client.post("/query", data={"question": "q"}, follow_redirects=True).get_data(as_text=True)
    page = answer({"unsupported": ["A <b>is</b> B [1]."], "complete": False})
    assert "compare with the source" in page and "A &lt;b&gt;is&lt;/b&gt; B [1]." in page and "Not every sentence" in page
    for check in (None, {"unsupported": [], "complete": True}):
        page = answer(check)
        assert "compare with the source" not in page and "Not every sentence" not in page
