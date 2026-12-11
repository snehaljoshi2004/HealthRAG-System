"""Tests for duplicate removal at ingestion and the benchmark's matching rules."""
from langchain.schema import Document

from src.evaluation.benchmark import first_hit_rank, passage_hit
from src.ingestion.ingestion import HealthcareDocumentIngestor

GOLD = ("Upper motor neuron signs include a positive Babinski sign. "
        "Lower motor neuron signs include muscle atrophy and fasciculations. "
        "Both together in one limb are characteristic of ALS.")


# ---------- Duplicate removal ----------

def test_duplicates_with_different_headings_are_removed():
    chunks = [
        Document(page_content="# ALS\n\n## Page nan\n\nSame body text.", metadata={"source_file": "a.md"}),
        Document(page_content="# ALS\n\n## Section\n\nSame   body text.", metadata={"source_file": "b.md"}),
        Document(page_content="Different text.", metadata={"source_file": "c.md"}),
    ]
    unique = HealthcareDocumentIngestor.remove_duplicate_chunks(chunks)
    assert [c.metadata["source_file"] for c in unique] == ["a.md", "c.md"]


def test_different_chunks_are_kept():
    chunks = [Document(page_content=t) for t in ["one", "two", "three"]]
    assert len(HealthcareDocumentIngestor.remove_duplicate_chunks(chunks)) == 3


# ---------- Benchmark matching ----------

def test_passage_hit_when_chunk_contains_the_whole_passage():
    assert passage_hit(GOLD, "Intro text. " + GOLD + " More text.")


def test_passage_hit_ignores_line_breaks_and_case():
    assert passage_hit(GOLD, GOLD.upper().replace(". ", ".\n"))


def test_passage_hit_when_chunking_split_the_passage():
    # Two of the three sentences landed in this chunk
    sentences = GOLD.split(". ")
    assert passage_hit(GOLD, sentences[0] + ". " + sentences[1] + ".")


def test_no_hit_for_unrelated_chunk():
    assert not passage_hit(GOLD, "Diabetes is diagnosed with an HbA1c of 6.5% or higher.")


def test_first_hit_rank():
    chunks = ["unrelated one", "unrelated two", GOLD]
    assert first_hit_rank(GOLD, chunks) == 3
    assert first_hit_rank(GOLD, ["nothing here"]) is None
