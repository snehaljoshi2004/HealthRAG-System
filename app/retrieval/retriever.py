# hybrid_retriever.py
import os
import re
import threading
import numpy as np
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import ChromaError
from typing import Dict, List, Tuple
from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document  # Add this import
from sentence_transformers import CrossEncoder
import torch
import logging

from app import settings
from app.paths import CHROMA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Very common English words. They appear in almost every chunk, so for BM25
# they add noise rather than meaning.
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves
""".split())

# The embedding model turns text into vectors. The index must be searched with the
# same model that built it, so the index records its model (see check_index_model).
# bge-small replaced BioBERT in December 2026: in app/evaluation/compare_embeddings.py
# it found the right passage in the top 5 for 88% of questions on its own (BioBERT: 48%),
# at a third of the size.
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LEGACY_EMBEDDING_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
EMBEDDING_MODEL = settings.text("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
INDEX_MODEL_FILE = "embedding_model.txt"
# Raise this when ingestion changes what it stores, so that an index built before is not used
# any more without anyone noticing. 2: pictures and split marks are removed from the text.
# 3 and 4: lab report summaries list other names of the tests.
INDEX_VERSION = 4

# The cross-encoder reranker is off by default: with bge-small, hybrid search alone
# matched or beat hybrid + reranker (Hit@5 86% vs 82%) and is about 10 times faster.
# USE_RERANKER=1 turns it back on.
USE_RERANKER = settings.flag("USE_RERANKER")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# Some models are trained to see an instruction in front of a search question (not in
# front of the passages); the bge model card recommends BGE_INSTRUCTION. It is off by
# default: measured with app/evaluation/compare_embeddings.py it changed the benchmark by
# at most one question out of 80, and all other results were measured without it.
# EMBEDDING_QUERY_INSTRUCTION turns it on.
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def query_instruction(model_name: str) -> str:
    # The space between instruction and question is added here: .env files drop spaces
    # at the end of a line, which would glue the two together
    setting = settings.text("EMBEDDING_QUERY_INSTRUCTION")
    return "" if setting.lower() in ("", "none") else setting + " "


def load_embeddings(model_name: str = EMBEDDING_MODEL, device: str = None,
                    instruction: str = None) -> HuggingFaceEmbeddings:
    """instruction: put in front of questions only. None = the model's usual one (see above).
    Passages are embedded without it, so changing it doesn't need a new index."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    instruction = query_instruction(model_name) if instruction is None else instruction
    logger.info(f"Loading embedding model {model_name} on {device}"
                + (f" (question instruction: {instruction.strip()!r})" if instruction else "") + "...")
    query_kwargs = {"normalize_embeddings": True, "prompt": instruction} if instruction else {}
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": device},
                                 encode_kwargs={"normalize_embeddings": True},
                                 query_encode_kwargs=query_kwargs)


def write_index_model(persist_directory: str, model_name: str) -> None:
    os.makedirs(persist_directory, exist_ok=True)
    with open(os.path.join(persist_directory, INDEX_MODEL_FILE), "w", encoding="utf-8") as f:
        f.write(f"{model_name}\n{INDEX_VERSION}\n")


def index_model(persist_directory: str):
    """The model that built the index; indexes from before this file existed were BioBERT.
    None if there is no index yet."""
    path = os.path.join(persist_directory, INDEX_MODEL_FILE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.readline().strip()
    return LEGACY_EMBEDDING_MODEL if os.path.isdir(persist_directory) else None


class IndexNotReady(RuntimeError):
    """There is no usable index: not built yet, being rebuilt, or built with another model."""


def index_version(persist_directory: str) -> int:
    """The INDEX_VERSION that built the index (the second line of the file; 1 if there is none)."""
    with open(os.path.join(persist_directory, INDEX_MODEL_FILE), encoding="utf-8") as f:
        lines = f.read().split()
    return int(lines[1]) if len(lines) > 1 and lines[1].isdecimal() else 1


def check_index_model(persist_directory: str, model_name: str) -> None:
    """Searching an index with a different model gives meaningless results and no error,
    so refuse to start instead."""
    built_with = index_model(persist_directory)
    if (built_with and built_with != model_name
            and not os.path.exists(os.path.join(persist_directory, INDEX_MODEL_FILE))):
        raise IndexNotReady(
            f"The index in {persist_directory} doesn't say which model built it: either building it "
            f"was interrupted, or it is from before December 2026 (built with {built_with}). "
            f"Rebuild it with: python -m app.ingestion.ingestion")
    if built_with and built_with != model_name:
        raise IndexNotReady(
            f"The index in {persist_directory} was built with {built_with}, but EMBEDDING_MODEL is "
            f"{model_name}. Rebuild it with: python -m app.ingestion.ingestion "
            f"(or set EMBEDDING_MODEL back to {built_with}).")
    if (os.path.exists(os.path.join(persist_directory, INDEX_MODEL_FILE))
            and index_version(persist_directory) != INDEX_VERSION):
        raise IndexNotReady(
            f"The index in {persist_directory} was built by another version of the app, which read "
            f"the documents differently. Rebuild it with: python -m app.ingestion.ingestion "
            f"(your uploads are kept).")


class HybridRetriever:
    # The web app answers several requests at once. The lock makes a change to the index happen
    # in one piece: without it, a question asked during an upload could use the old chunk list
    # with the new BM25 index and fail.
    _lock = threading.RLock()
    BATCH = 1000        # ChromaDB refuses more than 5,461 chunks at once

    def __init__(self, persist_directory=str(CHROMA_DIR), embedding_model=None, embeddings=None, use_reranker=None):
        self.persist_directory = persist_directory
        
        # Set device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        # Checked before ChromaDB opens the folder: opening a missing one creates an empty index,
        # which the next start would mistake for an old one
        if not os.path.isdir(persist_directory):
            raise IndexNotReady(f"No index found in {persist_directory}. "
                               "Build it first: python -m app.ingestion.ingestion")
        check_index_model(persist_directory, self.embedding_model)
        self.embeddings = embeddings or load_embeddings(self.embedding_model, self.device)
        
        # Load vector store
        logger.info("Loading vector store...")
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )
        
        # The BM25 index is built from ChromaDB at every start (0.05 s for the built-in documents).
        # It used to be saved to a file too, which could be out of date or damaged.
        self.chunks, self.bm25 = self._build_bm25()
        
        # Cross-encoder reranker: loaded only when used (it costs memory and time)
        self.use_reranker = USE_RERANKER if use_reranker is None else use_reranker
        self.cross_encoder = None
        if self.use_reranker:
            logger.info("Loading cross-encoder reranker...")
            self.cross_encoder = CrossEncoder(RERANKER_MODEL, device=self.device)
        
        logger.info("✓ Hybrid retriever ready!")
    
    def _try(self, use_index):
        """Run use_index(). If the index was rebuilt (python -m app.ingestion.ingestion) while the
        app is running, the old one is gone: open the new one and try again. While it is still
        being built, IndexNotReady is raised."""
        try:
            return use_index()
        except ChromaError:
            logger.info("The index has changed on disk: opening it again")
        try:
            with self._lock:
                SharedSystemClient.clear_system_cache()     # ChromaDB's own connection to the old index
                check_index_model(self.persist_directory, self.embedding_model)
                self.vectorstore = Chroma(persist_directory=self.persist_directory, embedding_function=self.embeddings)
                self.chunks, self.bm25 = self._build_bm25()
            return use_index()
        except ChromaError as e:
            logger.error(f"The index can't be read: {e}")
            raise IndexNotReady("The search index can't be read. Build it again: python -m app.ingestion.ingestion.")

    def _build_bm25(self) -> Tuple[List[Dict], BM25Okapi]:
        """Build the BM25 index from every chunk in ChromaDB"""
        logger.info("Creating BM25 index from chunks...")
        
        # Get all chunks from vectorstore
        all_docs = self.vectorstore.get()
        
        # Extract text content
        chunks = []
        for i, text in enumerate(all_docs['documents']):
            chunks.append({
                'id': i,
                'text': text,
                'metadata': all_docs['metadatas'][i] if all_docs['metadatas'] else {}
            })
        
        if not chunks:
            raise IndexNotReady(
                f"No documents found in {self.persist_directory}. "
                "Build the index first: python -m app.ingestion.ingestion"
            )
        
        # Prepare tokenized corpus for BM25
        tokenized_corpus = [self._tokenize(chunk['text']) for chunk in chunks]
        
        # Create BM25 index
        bm25 = BM25Okapi(tokenized_corpus)
        
        return chunks, bm25
    
    @staticmethod
    def _file_name(source: str) -> str:
        """File name from a stored 'source' path. Both kinds of slash are handled,
        because on Windows the same upload can be recorded as data\\uploads\\x.md
        or data/uploads\\x.md depending on whether the app or ingestion stored it."""
        return os.path.basename((source or '').replace('\\', '/'))
    
    def uploaded_chunk_counts(self) -> Dict[str, int]:
        """Number of chunks in ChromaDB for each uploaded file (by stored file name)"""
        data = self._try(lambda: self.vectorstore.get(where={'uploaded': True}, include=['metadatas']))
        counts = {}
        for metadata in data['metadatas']:
            name = self._file_name(metadata.get('source'))
            counts[name] = counts.get(name, 0) + 1
        return counts
    
    def remove_uploaded_file(self, stored_name: str) -> int:
        """
        Remove every chunk of one uploaded file from ChromaDB and rebuild BM25,
        so the document can no longer be found by either search.
        Returns how many chunks were removed.
        """
        with self._lock:
            data = self._try(lambda: self.vectorstore.get(where={'uploaded': True}, include=['metadatas']))
            ids = [chunk_id for chunk_id, metadata in zip(data['ids'], data['metadatas'])
                   if self._file_name(metadata.get('source')) == stored_name]
            for start in range(0, len(ids), self.BATCH):
                self.vectorstore.delete(ids=ids[start:start + self.BATCH])
            if ids:
                self.chunks, self.bm25 = self._build_bm25()
        logger.info(f"Removed {len(ids)} chunks of {stored_name}")
        return len(ids)
    
    def add_documents(self, chunks: List[Document]) -> int:
        """
        Add new chunks (e.g. from an upload) to ChromaDB and rebuild BM25,
        so both searches can find them. Chunks already in the index are skipped.
        Returns how many chunks were added.
        """
        with self._lock:
            self._try(lambda: self.vectorstore.get(limit=1))        # is the index still there?
            existing = {chunk['text'] for chunk in self.chunks}
            new_chunks = []
            for chunk in chunks:
                if chunk.page_content not in existing:
                    existing.add(chunk.page_content)
                    new_chunks.append(chunk)
            
            if not new_chunks:
                logger.info("All uploaded chunks are already in the index")
                return 0
            
            for start in range(0, len(new_chunks), self.BATCH):
                self.vectorstore.add_documents(new_chunks[start:start + self.BATCH])
            self.chunks, self.bm25 = self._build_bm25()
        logger.info(f"Added {len(new_chunks)} chunks; BM25 now covers {len(self.chunks)} chunks")
        return len(new_chunks)
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenizer for BM25:
        - words are runs of letters and digits, so punctuation doesn't stop matches
          ("ALS?" and "(ALS)." both become "als"); letters such as č and ž are kept
        - stopwords and single characters (answer options like "A.", stray letters)
          are dropped, because they match almost everything"""
        return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in STOPWORDS]
    
    def word_rarity(self) -> Dict[str, float]:
        """How rare each word is in the index (BM25 IDF). The rarest words in a sentence say
        what it is about: in "the maximum daily dose of paracetamol is 32 mg" that is
        "paracetamol", not "dose" or "daily". Used by the guard's number check."""
        return getattr(self.bm25, "idf", {}) or {}

    # The constant of Reciprocal Rank Fusion: how little the exact rank matters. The usual 60 is
    # made for huge collections. Here each search returns 20 of about 70 passages, so with 60 the
    # last passage of both lists (2/80) beat the best one of a single list (1/61). Measured on
    # 94 questions (python -m app.evaluation.benchmark --fusion): Hit@5 89% with 60, 98% with 1.
    RRF_K = 1

    def hybrid_search(self, query: str, k: int = 20, include_uploads: bool = True) -> List[Dict]:
        """
        Get k candidates from vector search and k from BM25, then merge them
        with Reciprocal Rank Fusion: each list adds 1 / (RRF_K + rank).
        RRF uses only positions, so the two incompatible score scales are never
        mixed, and a chunk found by both lists gets credit from both.
        include_uploads=False searches the built-in documents only.
        Returns the candidates sorted by RRF score, best first.
        """
        candidates = {}  # chunk text -> candidate
        # Vector search (rank 1 = closest in meaning)
        vector_results = self._try(lambda: self.vectorstore.similarity_search_with_score(
            query, k=k, **({} if include_uploads else {'filter': {'uploaded': {'$ne': True}}})))
        with self._lock:
            chunks, bm25 = self.chunks, self.bm25       # two that belong together
        for rank, (doc, _distance) in enumerate(vector_results, 1):
            candidates[doc.page_content] = {
                'document': doc,
                'text': doc.page_content,
                'vector_rank': rank,
                'bm25_rank': None,
            }

        # BM25 search (rank 1 = best keyword match)
        bm25_scores = bm25.get_scores(self._tokenize(query))
        if not include_uploads:
            bm25_scores = np.where([c['metadata'].get('uploaded') is True for c in chunks], 0, bm25_scores)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:k]
        for rank, idx in enumerate(bm25_top_indices, 1):
            if bm25_scores[idx] <= 0:
                break  # no query word appears in this or any lower-ranked chunk
            text = chunks[idx]['text']
            if text not in candidates:
                candidates[text] = {
                    'document': Document(page_content=text, metadata=chunks[idx]['metadata']),
                    'text': text,
                    'vector_rank': None,
                    'bm25_rank': None,
                }
            candidates[text]['bm25_rank'] = rank

        # Reciprocal Rank Fusion
        for cand in candidates.values():
            cand['rrf_score'] = sum(
                1.0 / (self.RRF_K + r) for r in (cand['vector_rank'], cand['bm25_rank']) if r
            )

        return sorted(candidates.values(), key=lambda c: c['rrf_score'], reverse=True)
    
    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Rescore candidates with the cross-encoder, which reads the question and
        each passage together, and order them by its score alone.
        The raw score is turned into a 0-1 relevance value with a sigmoid.
        """
        if not candidates:
            return []
        
        pairs = [[query, cand['text']] for cand in candidates]
        cross_scores = np.asarray(self.cross_encoder.predict(pairs, show_progress_bar=False), dtype=float)
        relevance = 1.0 / (1.0 + np.exp(-cross_scores))
        
        best = np.argsort(relevance)[::-1][:top_k]
        return [(candidates[i]['document'], float(relevance[i])) for i in best]
    
    def match_score(self, candidate: Dict) -> float:
        """The score shown when the reranker is off: the RRF score that ordered the
        passages, scaled to 0-1 (1 = ranked first by both keyword and meaning search).
        A passage found by only one search scores at most 0.5, so above 0.5 means that both
        searches ranked it high. (Similarity from the meaning search alone was
        tried first, but it can disagree with the order: for the Babinski question the
        right passage, ranked first, had the lowest similarity.)"""
        return candidate['rrf_score'] / (2.0 / (self.RRF_K + 1))

    def own_results(self, query: str) -> Document:
        """The summary of the person's uploaded lab report that fits the question best (the newest
        if none fits better), or None if there is no lab report."""
        with self._lock:
            chunks, bm25 = self.chunks, self.bm25
        reports = [i for i, c in enumerate(chunks) if c['metadata'].get('uploaded') and c['metadata'].get('lab_summary')]
        if not reports:
            return None
        scores = bm25.get_scores(self._tokenize(query))
        best = max(reports, key=lambda i: (scores[i], i))
        return Document(page_content=chunks[best]['text'], metadata=chunks[best]['metadata'])

    def retrieve(self, query: str, k: int = 5, use_reranker: bool = None,
                 include_uploads: bool = True) -> List[Tuple[Document, float]]:
        """
        Complete retrieval pipeline:
        1. Hybrid search: 4k candidates from each method, merged with RRF
        2. With the reranker on: rerank the candidates with the cross-encoder, keep the top k.
           Off (the default): keep the top k by RRF, with their match score (see match_score).
        """
        use_reranker = self.use_reranker if use_reranker is None else use_reranker
        candidates = self.hybrid_search(query, k=k * 4, include_uploads=include_uploads)
        
        if not use_reranker:
            return [(c['document'], self.match_score(c)) for c in candidates[:k]]
        
        if self.cross_encoder is None:          # turned on for this call only (benchmark)
            self.cross_encoder = CrossEncoder(RERANKER_MODEL, device=self.device)
        return self.rerank(query, candidates, top_k=k)

# For testing
if __name__ == "__main__":
    retriever = HybridRetriever()
    
    # Test with sample queries
    test_queries = [
        "What is the significance of positive Babinski sign with muscle atrophy?",
        "How does imatinib work in GIST patients?",
        "What are the diagnostic criteria for diabetes?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        results = retriever.retrieve(query, k=3)
        
        for i, (doc, score) in enumerate(results):
            print(f"\n--- Result {i+1} (Score: {score:.4f}) ---")
            print(f"Source: {doc.metadata.get('source_file', 'Unknown')}")
            print(f"Preview: {doc.page_content[:200]}...")