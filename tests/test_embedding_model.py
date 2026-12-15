"""The index must be searched with the model that built it: a mismatch gives
meaningless results without any error, so the app refuses to start instead."""
import pytest
from src.retrieval.retriever import (DEFAULT_EMBEDDING_MODEL, LEGACY_EMBEDDING_MODEL, check_index_model, index_model,
                                     write_index_model)


def test_no_index_yet(tmp_path):
    assert index_model(str(tmp_path / "chroma_db")) is None
    check_index_model(str(tmp_path / "chroma_db"), "BAAI/bge-small-en-v1.5")      # nothing to compare


def test_index_from_before_the_record_was_biobert(tmp_path):
    folder = tmp_path / "chroma_db"
    folder.mkdir()
    assert index_model(str(folder)) == LEGACY_EMBEDDING_MODEL
    check_index_model(str(folder), LEGACY_EMBEDDING_MODEL)
    with pytest.raises(RuntimeError, match="was built with pritamdeka"):
        check_index_model(str(folder), DEFAULT_EMBEDDING_MODEL)       # the new default needs a rebuild


def test_recorded_model_must_match(tmp_path):
    folder = str(tmp_path / "chroma_db")
    write_index_model(folder, "BAAI/bge-small-en-v1.5")
    assert index_model(folder) == "BAAI/bge-small-en-v1.5"
    check_index_model(folder, "BAAI/bge-small-en-v1.5")
    with pytest.raises(RuntimeError, match="python -m src.ingestion.ingestion"):
        check_index_model(folder, LEGACY_EMBEDDING_MODEL)


def test_question_instruction_is_off_unless_set(monkeypatch):
    # off by default: measured, it made no difference (Dec 15, compare_embeddings)
    from src.retrieval.retriever import BGE_INSTRUCTION, query_instruction
    monkeypatch.delenv("EMBEDDING_QUERY_INSTRUCTION", raising=False)
    assert query_instruction("BAAI/bge-small-en-v1.5") == ""
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", BGE_INSTRUCTION)
    assert query_instruction("BAAI/bge-small-en-v1.5") == BGE_INSTRUCTION
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", "none")
    assert query_instruction("BAAI/bge-small-en-v1.5") == ""


def test_comparison_runs_are_merged_not_overwritten(tmp_path, monkeypatch):
    # A run with --only used to erase the results of the other models (Dec 15)
    import json
    from src.evaluation import compare_embeddings
    monkeypatch.setattr(compare_embeddings, "OUT_DIR", tmp_path)
    first = [{"label": "BioBERT", "model": "x", "modes": {}}, {"label": "bge-small", "model": "y", "modes": {"v": 1}}]
    compare_embeddings.save_results(first, 5, 80)
    compare_embeddings.save_results([{"label": "bge-small", "model": "y", "modes": {"v": 2}}], 5, 80)
    saved = json.loads((tmp_path / "embedding_comparison.json").read_text())["results"]
    assert [r["label"] for r in saved] == ["BioBERT", "bge-small"]
    assert saved[1]["modes"] == {"v": 2}
