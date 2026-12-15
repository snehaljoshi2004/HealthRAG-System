"""Retrieval benchmark for HealthRAG.

Run from the project root:
    python -m app.evaluation.benchmark            # all answerable questions, k = 5
    python -m app.evaluation.benchmark --limit 10 # quick check on 10 questions

It asks every answerable question in the evaluation set four ways
(vector only, BM25 only, hybrid search merged with RRF, and hybrid search +
cross-encoder rerank) and reports how often the correct passage comes back.
The app uses hybrid search without the reranker unless USE_RERANKER=1.

Writes:
    app/evaluation/results/benchmark_summary.json   (committed, quoted in the README)
    app/evaluation/results/benchmark_details.csv    (per-question results, not committed)
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime

import numpy as np

from app.paths import EVAL_DATA_DIR, RAW_DIR, RESULTS_DIR

EVAL_PATH = EVAL_DATA_DIR / "rag_dataset_clean.json"
OUT_DIR = RESULTS_DIR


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
    """Keep only questions whose correct passage exists in app/data/raw.
    The others can't be answered by any retriever, so they'd only add noise."""
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    corpus = normalize(" ".join(p.read_text(encoding="utf-8") for p in RAW_DIR.glob("*.md")))

    answerable, skipped = [], 0
    for item in data:
        gold = item.get("context") or ""
        if gold and normalize(gold) in corpus:
            answerable.append(item)
        else:
            skipped += 1

    if limit:
        answerable = answerable[:limit]
    return answerable, skipped


# ---------- The three retrieval modes ----------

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
    parser.add_argument("--k", type=int, default=5, help="results per question")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    questions, skipped = load_questions(args.limit)
    print(f"Answerable questions: {len(questions)} (skipped {skipped} whose passage is not in app/data/raw)")

    # Imported here so the matching helpers above can be used without loading models.
    from app.retrieval.retriever import HybridRetriever
    retriever = HybridRetriever()

    summary, rows = run(retriever, questions, args.k)
    print(f"Embedding model: {retriever.embedding_model}")
    print_table(summary, args.k, app=app_mode(retriever.use_reranker))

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
