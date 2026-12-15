"""Compare embedding models on the retrieval benchmark.

The embedding model turns text into vectors for the "vector" half of hybrid search.
The current one, BioBERT fine-tuned on NLI/STS (sentence similarity), is the weakest
part of retrieval: vector search alone finds the right passage in the top 5 for
only 48% of questions. This script tries other models and also reports their size,
because a smaller model needs less memory (which decides where the app can be hosted).

For each model it:
  1. builds a temporary index from data/raw (same chunks as the app; your uploads and
     your real index are not touched),
  2. runs the same 80-question benchmark as src/evaluation/benchmark.py,
  3. records size, index build time and search speed.

Run (needs internet the first time, to download each model; no LLM needed):
    python -m src.evaluation.compare_embeddings
    python -m src.evaluation.compare_embeddings --models BAAI/bge-small-en-v1.5 --limit 20
Results: a table, and eval_results/embedding_comparison.json.
"""
import argparse
import gc
import json
import logging
import os
import shutil
import tempfile
import time
from datetime import datetime

from src.evaluation.benchmark import OUT_DIR, load_questions, run
from src.retrieval.retriever import LEGACY_EMBEDDING_MODEL

CANDIDATES = [
    (LEGACY_EMBEDDING_MODEL, "BioBERT (used until December 2026), trained for sentence similarity (NLI/STS)"),
    ("NeuML/pubmedbert-base-embeddings", "PubMedBERT trained for medical search; same size as BioBERT"),
    ("BAAI/bge-small-en-v1.5", "small, trained for search (general English)"),
    ("abhinand/MedEmbed-small-v0.1", "bge-small fine-tuned for medical search"),
    ("sentence-transformers/all-MiniLM-L6-v2", "tiny, general purpose"),
]


def model_size(embeddings):
    """Parameters (millions), weight memory in float32 (MB), vector size."""
    model = embeddings._client if hasattr(embeddings, "_client") else embeddings.client
    params = sum(p.numel() for p in model.parameters())
    return round(params / 1e6, 1), round(params * 4 / 2**20), model.get_sentence_embedding_dimension()


def evaluate(model_name, questions, k, work):
    """Build a temporary index with this model and benchmark it."""
    import torch
    from src.ingestion.ingestion import HealthcareDocumentIngestor
    from src.retrieval.retriever import HybridRetriever, load_embeddings

    folder = os.path.join(work, model_name.replace("/", "_"))
    start = time.perf_counter()
    embeddings = load_embeddings(model_name)
    load_seconds = time.perf_counter() - start
    params_m, weights_mb, dims = model_size(embeddings)

    ingestor = HealthcareDocumentIngestor(persist_directory=os.path.join(folder, "chroma_db"),
                                          embeddings=embeddings, embedding_model=model_name)
    # data/raw only: uploads are personal and would make the comparison depend on who runs it
    chunks = ingestor.chunk_documents(ingestor.collect_documents("data/raw", uploads_directory=""))
    start = time.perf_counter()
    ingestor.ingest_documents(chunks)
    index_seconds = time.perf_counter() - start

    retriever = HybridRetriever(persist_directory=os.path.join(folder, "chroma_db"),
                                bm25_index_path=os.path.join(folder, "bm25_index.pkl"),
                                embedding_model=model_name, embeddings=embeddings, use_reranker=True)
    summary, _ = run(retriever, questions, k)

    del retriever, ingestor, embeddings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": model_name, "params_millions": params_m, "weights_mb": weights_mb, "dimensions": dims,
            "chunks": len(chunks), "load_seconds": round(load_seconds, 1),
            "index_seconds": round(index_seconds, 1), "modes": summary}


def print_results(results, k):
    ok = [r for r in results if "error" not in r]
    print(f"\nRetrieval benchmark, {k} results per question (Hit@1 / Hit@5 / MRR@5)\n")
    print(f"| {'Model':36} | Size | {'Vector only':18} | {'Hybrid (the app)':18} | {'Hybrid + rerank':18} |")
    print(f"|{'-' * 38}|------|{'-' * 20}|{'-' * 20}|{'-' * 20}|")
    for r in ok:
        modes = r["modes"]
        def cell(m):
            return f"{m['hit_at_1']:.0%} / {m['hit_at_5']:.0%} / {m['mrr_at_5']:.2f}"
        print(f"| {r['model'].split('/')[-1][:36]:36} | {r['params_millions']:>3.0f}M "
              f"| {cell(modes['Vector only']):18} | {cell(modes['Hybrid (RRF, no rerank)']):18} "
              f"| {cell(modes['Hybrid + rerank']):18} |")
    for r in results:
        if "error" in r:
            print(f"\n{r['model']}: not tested ({r['error']})")
    print("\nSize = parameters; weights need about 4 MB per million in memory (float32).")
    print("BM25 only does not depend on the embedding model, so it is the same in every row.")


def main():
    parser = argparse.ArgumentParser(description="Compare embedding models on the retrieval benchmark")
    parser.add_argument("--models", nargs="+", default=[name for name, _ in CANDIDATES])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    questions, skipped = load_questions(args.limit)
    print(f"Answerable questions: {len(questions)} (skipped {skipped} whose passage is not in data/raw)")
    work = tempfile.mkdtemp(prefix="embed_compare_")
    results = []
    try:
        for name in args.models:
            print(f"\n{name} ...", flush=True)
            try:
                results.append(evaluate(name, questions, args.k, work))
                print(f"  done: {results[-1]['params_millions']}M parameters, "
                      f"index built in {results[-1]['index_seconds']} s")
            except Exception as e:      # a model that fails to download shouldn't stop the others
                results.append({"model": name, "error": f"{type(e).__name__}: {str(e)[:150]}"})
                print(f"  failed: {results[-1]['error']}")
    finally:
        shutil.rmtree(work, ignore_errors=True)   # Windows may keep a file open; that's fine

    print_results(results, args.k)
    OUT_DIR.mkdir(exist_ok=True)
    notes = dict(CANDIDATES)
    for r in results:
        r["note"] = notes.get(r["model"], "")
    out = OUT_DIR / "embedding_comparison.json"
    out.write_text(json.dumps({"date": datetime.now().strftime("%Y-%m-%d"), "k": args.k,
                               "questions": len(questions), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
