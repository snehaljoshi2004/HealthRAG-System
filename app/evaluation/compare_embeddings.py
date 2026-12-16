"""Compare embedding models on the retrieval benchmark.

The embedding model turns text into vectors for the "vector" half of hybrid search.
Until December 2026 it was BioBERT, trained for sentence similarity: vector search alone
found the right passage in the top 5 for only 48% of questions. This comparison is why it
was replaced by bge-small. It also reports each model's size,
because a smaller model needs less memory (which decides where the app can be hosted).

For each model it:
  1. builds a temporary index from app/data/raw (same chunks as the app; your uploads and
     your real index are not touched),
  2. runs the same 94-question benchmark as app/evaluation/benchmark.py,
  3. records size, index build time and search speed.

Run (needs internet the first time, to download each model; no LLM needed):
    python -m app.evaluation.compare_embeddings
    python -m app.evaluation.compare_embeddings --only bge-small "bge-small + instruction"
    python -m app.evaluation.compare_embeddings --only bge-small --chunk-sizes 450 600 800
--chunk-sizes tests how long the passages should be (in tokens; the app uses 800), and is not saved.
Don't compare much shorter ones this way: a hit needs half of the right passage in one piece, and at
200 tokens 13 of the 94 right passages are cut up so much that they can never count as found.
Results: a table, and app/evaluation/results/embedding_comparison.json
(only with all questions and k = 5; a quick check with --limit or --k is not saved).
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

from app.evaluation.benchmark import OUT_DIR, STANDARD_K, is_full_run, load_questions, positive, run
from app.paths import RAW_DIR
from app.retrieval.retriever import BGE_INSTRUCTION, LEGACY_EMBEDDING_MODEL

# (label, model, instruction in front of questions, note). "" = no instruction.
CANDIDATES = [
    ("BioBERT", LEGACY_EMBEDDING_MODEL, "", "used until December 2026, trained for sentence similarity (NLI/STS)"),
    ("PubMedBERT", "NeuML/pubmedbert-base-embeddings", "", "trained for medical search; same size as BioBERT"),
    ("bge-small", "BAAI/bge-small-en-v1.5", "", "small, trained for search (general English)"),
    ("bge-small + instruction", "BAAI/bge-small-en-v1.5", BGE_INSTRUCTION,
     "the same, with the question instruction its model card recommends"),
    ("MedEmbed-small", "abhinand/MedEmbed-small-v0.1", "", "bge-small fine-tuned for medical search"),
    ("MedEmbed-small + instruction", "abhinand/MedEmbed-small-v0.1", BGE_INSTRUCTION, "the same, with the bge instruction"),
    ("all-MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2", "", "tiny, general purpose"),
]


def model_size(embeddings):
    """Parameters (millions), weight memory in float32 (MB), vector size."""
    model = embeddings._client if hasattr(embeddings, "_client") else embeddings.client
    params = sum(p.numel() for p in model.parameters())
    return round(params / 1e6, 1), round(params * 4 / 2**20), model.get_sentence_embedding_dimension()


def evaluate(label, model_name, instruction, questions, k, work, chunk_size=None):
    """Build a temporary index with this model and benchmark it."""
    import torch
    from app.ingestion.ingestion import HealthcareDocumentIngestor
    from app.retrieval.retriever import HybridRetriever, load_embeddings

    folder = os.path.join(work, label.replace(" ", "_").replace("+", "plus").replace(",", ""))
    start = time.perf_counter()
    embeddings = load_embeddings(model_name, instruction=instruction)
    load_seconds = time.perf_counter() - start
    params_m, weights_mb, dims = model_size(embeddings)

    ingestor = HealthcareDocumentIngestor(persist_directory=os.path.join(folder, "chroma_db"),
                                          embeddings=embeddings, embedding_model=model_name,
                                          **({"chunk_size": chunk_size, "chunk_overlap": chunk_size // 8} if chunk_size else {}))
    # The built-in documents only: uploads are personal and would make the comparison depend on who runs it
    chunks = ingestor.chunk_documents(ingestor.collect_documents(str(RAW_DIR), uploads_directory=""))
    start = time.perf_counter()
    ingestor.ingest_documents(chunks)
    index_seconds = time.perf_counter() - start

    retriever = HybridRetriever(persist_directory=os.path.join(folder, "chroma_db"),
                                embedding_model=model_name, embeddings=embeddings, use_reranker=True)
    summary, _ = run(retriever, questions, k)

    del retriever, ingestor, embeddings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"label": label, "model": model_name, "instruction": instruction, "params_millions": params_m, "weights_mb": weights_mb, "dimensions": dims,
            "chunks": len(chunks), "load_seconds": round(load_seconds, 1),
            "index_seconds": round(index_seconds, 1), "modes": summary}


def print_results(results, k):
    ok = [r for r in results if "error" not in r]
    print(f"\nRetrieval benchmark, {k} results per question (Hit@1 / Hit@{k} / MRR@{k})\n")
    print(f"| {'Model':36} | Size | {'Vector only':18} | {'Hybrid (the app)':18} | {'Hybrid + rerank':18} |")
    print(f"|{'-' * 38}|------|{'-' * 20}|{'-' * 20}|{'-' * 20}|")
    for r in ok:
        modes = r["modes"]
        def cell(m):
            return f"{m['hit_at_1']:.0%} / {m[f'hit_at_{k}']:.0%} / {m[f'mrr_at_{k}']:.2f}"
        print(f"| {r['label'][:36]:36} | {r['params_millions']:>3.0f}M "
              f"| {cell(modes['Vector only']):18} | {cell(modes['Hybrid (RRF, no rerank)']):18} "
              f"| {cell(modes['Hybrid + rerank']):18} |")
    for r in results:
        if "error" in r:
            print(f"\n{r['label']}: not tested ({r['error']})")
    print("\nSize = parameters; weights need about 4 MB per million in memory (float32).")
    print("BM25 only does not depend on the embedding model, so it is the same in every row.")


def main():
    parser = argparse.ArgumentParser(description="Compare embedding models on the retrieval benchmark")
    parser.add_argument("--only", nargs="+", default=None,
                        help="labels or model names to test, e.g. --only bge-small \"bge-small + instruction\"")
    parser.add_argument("--k", type=positive, default=STANDARD_K)
    parser.add_argument("--limit", type=positive, default=None, help="only the first N questions (not saved)")
    parser.add_argument("--chunk-sizes", nargs="+", type=positive, default=None, metavar="TOKENS",
                        help="test these passage lengths instead of the app's 800 (not saved)")
    args = parser.parse_args()
    unknown = [name for name in args.only or [] if not any(name in c[:2] for c in CANDIDATES)]
    if unknown:
        parser.error(f"unknown model: {', '.join(unknown)}. Choose from: {', '.join(c[0] for c in CANDIDATES)}")
    logging.disable(logging.INFO)

    questions, skipped = load_questions(args.limit)
    print(f"Answerable questions: {len(questions)} (skipped {skipped} whose passage is not in app/data/raw as text)")
    work = tempfile.mkdtemp(prefix="embed_compare_")
    results = []
    try:
        chosen = [c for c in CANDIDATES if not args.only or c[0] in args.only or c[1] in args.only]
        runs = [(f"{c[0]}, {size} tokens" if size else c[0], *c[1:], size)
                for c in chosen for size in args.chunk_sizes or [None]]
        for label, name, instruction, note, size in runs:
            print(f"\n{label} ({name}) ...", flush=True)
            try:
                results.append(evaluate(label, name, instruction, questions, args.k, work, size))
                results[-1]["note"] = note
                print(f"  done: {results[-1]['params_millions']}M parameters, {results[-1]['chunks']} passages, "
                      f"index built in {results[-1]['index_seconds']} s")
            except Exception as e:      # a model that fails to download shouldn't stop the others
                results.append({"label": label, "model": name, "note": note,
                                "error": f"{type(e).__name__}: {str(e)[:150]}"})
                print(f"  failed: {results[-1]['error']}")
    finally:
        shutil.rmtree(work, ignore_errors=True)   # Windows may keep a file open; that's fine

    print_results(results, args.k)
    if args.chunk_sizes:
        print("\nNot saved: this was a test of passage lengths")
        return
    if not is_full_run(args):
        print(f"\nQuick check, not saved: only a run on all questions with k = {STANDARD_K} is saved")
        return
    measured = [r for r in results if "error" not in r]     # a failed run must not replace a good result
    if not measured:
        print("\nNothing was measured, so the saved results were not changed")
        return
    out = save_results(measured, args.k, len(questions))
    print(f"\nSaved {out} (results of earlier runs for other models are kept)")


def save_results(results, k, questions):
    """Merge into the saved file by label, so a run with --only doesn't erase the others."""
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "embedding_comparison.json"
    saved = {}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old.get("k") == k:
            saved = {r.get("label", r["model"]): r for r in old.get("results", [])}
    today = datetime.now().strftime("%Y-%m-%d")
    for r in results:
        r["date"] = today
        saved[r["label"]] = r
    order = [label for label, *_ in CANDIDATES]
    merged = sorted(saved.values(), key=lambda r: order.index(r["label"]) if r.get("label") in order else len(order))
    out.write_text(json.dumps({"k": k, "questions": questions, "results": merged}, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
