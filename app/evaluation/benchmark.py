"""Retrieval benchmark for HealthRAG.

Run from the project root:
    python -m app.evaluation.benchmark            # all answerable questions, k = 5
    python -m app.evaluation.benchmark --limit 10 # quick check on 10 questions, not saved
    python -m app.evaluation.benchmark --fusion   # test other ways to merge the two searches, not saved

It asks every answerable question in the evaluation set four ways
(vector only, BM25 only, hybrid search merged with RRF, and hybrid search +
cross-encoder rerank) and reports how often the correct passage comes back.
The app uses hybrid search without the reranker unless USE_RERANKER=1.

Your uploads are left out, so the result doesn't depend on who runs it.

Writes (only for a full run: all questions, k = 5):
    app/evaluation/results/benchmark_summary.json   (committed, quoted in the README)
    app/evaluation/results/benchmark_details.csv    (per-question results, not committed)
"""
import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from app.paths import CHROMA_DIR, EVAL_DATA_DIR, RAW_DIR, RESULTS_DIR

EVAL_PATH = EVAL_DATA_DIR / "rag_dataset_clean.json"
OUT_DIR = RESULTS_DIR
STANDARD_K = 5      # the published results (README, Evaluate page) are for the top 5


def positive(value: str) -> int:
    """A whole number of at least 1, for command-line options."""
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, not {value!r}")
    return int(value)


def is_full_run(args) -> bool:
    """Only a full run may replace the published results, not a quick check on a few questions."""
    return args.limit is None and args.k == STANDARD_K


@contextmanager
def index_without_uploads():
    """A retriever on a temporary copy of the index, without any uploaded files: your own
    uploads don't change the results, and your real index is never changed."""
    from app.retrieval.retriever import HybridRetriever     # here, because it loads slowly
    if not CHROMA_DIR.is_dir():
        sys.exit("No index found (chroma_db). Build it first: python -m app.ingestion.ingestion")
    work = tempfile.mkdtemp(prefix="healthrag_eval_")
    try:
        shutil.copytree(CHROMA_DIR, f"{work}/chroma_db")
        retriever = HybridRetriever(persist_directory=f"{work}/chroma_db")
        for name in list(retriever.uploaded_chunk_counts()):
            retriever.remove_uploaded_file(name)
        yield retriever
    finally:
        shutil.rmtree(work, ignore_errors=True)     # Windows may keep a file open; that's fine


# ---------- Matching: did we retrieve the correct passage? ----------

def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so line breaks don't break matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def sentences(text: str):
    """Split a passage into sentences, ignoring very short fragments."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if len(p.strip()) >= 30]


def passage_hit(gold: str, chunk: str) -> bool:
    """A chunk counts as a hit if it contains the gold passage, or at least
    half of its sentences. The second rule matters because chunking can split
    one passage across two chunks."""
    g, c = normalize(gold), normalize(chunk)
    if g in c:
        return True
    sents = [normalize(s) for s in sentences(gold)]
    if not sents:
        return False
    found = sum(1 for s in sents if s in c)
    return found / len(sents) >= 0.5


def first_hit_rank(gold: str, chunks):
    """1-based rank of the first chunk that matches, or None."""
    for i, chunk in enumerate(chunks):
        if passage_hit(gold, chunk):
            return i + 1
    return None


# ---------- Questions ----------

def load_questions(limit=None):
    """Keep only questions whose correct passage exists as text in app/data/raw. The others can't
    be answered by any retriever, so they'd only add noise: for 5 of the 99 it is a picture. Passages are cleaned the same way as the documents in the index."""
    from app.ingestion.ingestion import HealthcareDocumentIngestor      # here, because it loads slowly
    clean = HealthcareDocumentIngestor.clean_text
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    corpus = normalize(" ".join(clean(p.read_text(encoding="utf-8")) for p in RAW_DIR.glob("*.md")))

    answerable, skipped = [], 0
    for item in data:
        gold = clean(item.get("context") or "").strip()
        if gold and normalize(gold) in corpus:
            answerable.append({**item, "context": gold})
        else:
            skipped += 1

    if limit:
        answerable = answerable[:limit]
    return answerable, skipped


# ---------- The four retrieval modes ----------

def search_vector(retriever, question, k):
    results = retriever.vectorstore.similarity_search_with_score(question, k=k)
    return [doc.page_content for doc, _ in results]


def search_bm25(retriever, question, k):
    scores = retriever.bm25.get_scores(retriever._tokenize(question))
    top = np.argsort(scores)[::-1][:k]
    return [retriever.chunks[i]["text"] for i in top]


def search_hybrid(retriever, question, k):
    return [doc.page_content for doc, _ in retriever.retrieve(question, k=k, use_reranker=False)]


def search_rerank(retriever, question, k):
    return [doc.page_content for doc, _ in retriever.retrieve(question, k=k, use_reranker=True)]


MODES = {
    "Vector only": search_vector,
    "BM25 only": search_bm25,
    "Hybrid (RRF, no rerank)": search_hybrid,
    "Hybrid + rerank": search_rerank,
}


# ---------- Run ----------

def run(retriever, questions, k):
    per_mode = {name: {"ranks": [], "ms": []} for name in MODES}
    rows = []

    # Warm-up so the first timed query doesn't include model loading.
    for fn in MODES.values():
        fn(retriever, "warm-up query", k)

    for i, item in enumerate(questions, 1):
        row = {"id": item.get("id"), "question": item["question"][:80]}
        for name, fn in MODES.items():
            start = time.perf_counter()
            chunks = fn(retriever, item["question"], k)
            per_mode[name]["ms"].append((time.perf_counter() - start) * 1000)
            rank = first_hit_rank(item["context"], chunks)
            per_mode[name]["ranks"].append(rank)
            row[name] = rank or ""
        rows.append(row)
        print(f"  {i}/{len(questions)} done", end="\r")
    print()

    summary = {}
    for name, d in per_mode.items():
        ranks = d["ranks"]
        n = len(ranks)
        summary[name] = {
            "hit_at_1": sum(1 for r in ranks if r == 1) / n,
            f"hit_at_{k}": sum(1 for r in ranks if r) / n,
            f"mrr_at_{k}": sum(1 / r for r in ranks if r) / n,
            "avg_ms": float(np.mean(d["ms"])),
        }
    return summary, rows


# ---------- Ways to merge the two searches ----------

def fuse(vector, bm25, rrf_k, vector_weight=1.0):
    """Reciprocal Rank Fusion of two ranked lists, as in HybridRetriever.hybrid_search."""
    scores = {}
    for texts, weight in ((vector, vector_weight), (bm25, 1.0)):
        for rank, text in enumerate(texts, 1):
            scores[text] = scores.get(text, 0) + weight / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def compare_fusion(retriever, questions, k):
    """RRF's usual constant (60) comes from searches over huge collections. Here each search returns
    20 of about 70 passages, so most passages are in both lists, and even the last one of both
    (2/80) beats the best one of a single search (1/61). Smaller constants trust the top ranks more.
    The questions are also scored in two halves: a setting that is best in only one half is luck."""
    lists = []
    for q in questions:
        scores = retriever.bm25.get_scores(retriever._tokenize(q["question"]))
        bm25 = [retriever.chunks[i]["text"] for i in np.argsort(scores)[::-1][:k * 4] if scores[i] > 0]
        lists.append((q["context"], search_vector(retriever, q["question"], k * 4), bm25))
    settings = [("Vector only", lambda v, b: v)]
    for rrf_k in (60, 20, 10, 5, 1):
        for weight in (1, 2, 3):
            name = f"RRF k={rrf_k}" + (f", vector x{weight}" if weight > 1 else "") + (" (the app)" if (rrf_k, weight) == (60, 1) else "")
            settings.append((name, lambda v, b, rrf_k=rrf_k, weight=weight: fuse(v, b, rrf_k, weight)))
    print(f"\n| {'Merging':26} | Hit@1 | Hit@{k} | MRR@{k} | Hit@{k} in half A / B |")
    print(f"|{'-' * 28}|-------|-------|-------|---------------------|")
    for name, merge in settings:
        ranks = [first_hit_rank(gold, merge(v, b)[:k]) for gold, v, b in lists]
        def share(rs, hit):
            return sum(map(hit, rs)) / max(len(rs), 1)
        print(f"| {name:26} | {share(ranks, lambda r: r == 1):5.0%} | {share(ranks, bool):5.0%} | "
              f"{share(ranks, lambda r: 1 / r if r else 0):5.2f} | {share(ranks[::2], bool):8.0%} / {share(ranks[1::2], bool):.0%}")


def app_mode(use_reranker):
    return "Hybrid + rerank" if use_reranker else "Hybrid (RRF, no rerank)"


def print_table(summary, k, app=None):
    print(f"\n| Mode | Hit@1 | Hit@{k} | MRR@{k} | Avg time |")
    print("|---|---|---|---|---|")
    for name, m in summary.items():
        label = f"{name} (the app)" if name == app else name
        print(f"| {label} | {m['hit_at_1']:.0%} | {m[f'hit_at_{k}']:.0%} | "
              f"{m[f'mrr_at_{k}']:.2f} | {m['avg_ms']:.0f} ms |")


def main():
    parser = argparse.ArgumentParser(description="Benchmark HealthRAG retrieval")
    parser.add_argument("--k", type=positive, default=STANDARD_K, help="results per question")
    parser.add_argument("--limit", type=positive, default=None, help="only the first N questions (not saved)")
    parser.add_argument("--fusion", action="store_true", help="test other ways to merge the two searches (not saved)")
    args = parser.parse_args()

    questions, skipped = load_questions(args.limit)
    print(f"Answerable questions: {len(questions)} (skipped {skipped} whose passage is not in app/data/raw as text)")

    if not questions:
        sys.exit(f"Nothing to measure: no question's passage was found in {RAW_DIR}")

    if args.fusion:
        with index_without_uploads() as retriever:
            compare_fusion(retriever, questions, args.k)
        return

    with index_without_uploads() as retriever:
        summary, rows = run(retriever, questions, args.k)
    print(f"Embedding model: {retriever.embedding_model}")
    print_table(summary, args.k, app=app_mode(retriever.use_reranker))

    if not is_full_run(args):
        print(f"\nQuick check, not saved: only a run on all questions with k = {STANDARD_K} replaces the published results")
        return
    OUT_DIR.mkdir(exist_ok=True)
    result = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "k": args.k,
        "questions": len(questions),
        "skipped_not_in_corpus": skipped,
        "device": retriever.device,
        "embedding_model": retriever.embedding_model,
        "app_mode": app_mode(retriever.use_reranker),
        "modes": summary,
    }
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(OUT_DIR / "benchmark_details.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {OUT_DIR / 'benchmark_summary.json'} and {OUT_DIR / 'benchmark_details.csv'}")


if __name__ == "__main__":
    main()
