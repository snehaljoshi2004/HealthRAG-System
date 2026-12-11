# hybrid_retriever.py
import os
import pickle
import numpy as np
from typing import List, Tuple, Dict, Any
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document  # Add this import
from sentence_transformers import CrossEncoder
import torch
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridRetriever:
    def __init__(self, persist_directory="./chroma_db", bm25_index_path="./bm25_index.pkl"):
        self.persist_directory = persist_directory
        self.bm25_index_path = bm25_index_path
        
        # Set device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Load embeddings (same as before)
        logger.info("Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb",
            model_kwargs={"device": self.device},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Load vector store
        logger.info("Loading vector store...")
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )
        
        # Load or create BM25 index
        self.chunks, self.bm25 = self._load_or_create_bm25()
        
        # Load cross-encoder for reranking
        logger.info("Loading cross-encoder reranker...")
        self.cross_encoder = CrossEncoder(
            'cross-encoder/ms-marco-MiniLM-L-6-v2',
            device=self.device
        )
        
        logger.info("✓ Hybrid retriever ready!")
    
    def _load_or_create_bm25(self) -> Tuple[List[Dict], BM25Okapi]:
        """Load existing BM25 index or create a new one"""
        
        # Check if BM25 index exists
        if os.path.exists(self.bm25_index_path):
            logger.info("Loading existing BM25 index...")
            with open(self.bm25_index_path, 'rb') as f:
                return pickle.load(f)
        
        # Create new BM25 index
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
        
        # Prepare tokenized corpus for BM25
        tokenized_corpus = [self._tokenize(chunk['text']) for chunk in chunks]
        
        # Create BM25 index
        bm25 = BM25Okapi(tokenized_corpus)
        
        # Save for future use
        logger.info(f"Saving BM25 index to {self.bm25_index_path}")
        with open(self.bm25_index_path, 'wb') as f:
            pickle.dump((chunks, bm25), f)
        
        return chunks, bm25
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for BM25"""
        return text.lower().split()
    
    # Standard constant for Reciprocal Rank Fusion (from the original RRF paper)
    RRF_K = 60

    def hybrid_search(self, query: str, k: int = 20) -> List[Dict]:
        """
        Get k candidates from vector search and k from BM25, then merge them
        with Reciprocal Rank Fusion: each list adds 1 / (60 + rank).
        RRF uses only positions, so the two incompatible score scales are never
        mixed, and a chunk found by both lists gets credit from both.
        Returns the candidates sorted by RRF score, best first.
        """
        candidates = {}  # chunk text -> candidate

        # Vector search (rank 1 = closest in meaning)
        vector_results = self.vectorstore.similarity_search_with_score(query, k=k)
        for rank, (doc, _distance) in enumerate(vector_results, 1):
            candidates[doc.page_content] = {
                'document': doc,
                'text': doc.page_content,
                'vector_rank': rank,
                'bm25_rank': None,
            }

        # BM25 search (rank 1 = best keyword match)
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:k]
        for rank, idx in enumerate(bm25_top_indices, 1):
            if bm25_scores[idx] <= 0:
                break  # no query word appears in this or any lower-ranked chunk
            text = self.chunks[idx]['text']
            if text not in candidates:
                candidates[text] = {
                    'document': Document(page_content=text, metadata=self.chunks[idx]['metadata']),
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
    
    def retrieve(self, query: str, k: int = 5, use_reranker: bool = True) -> List[Tuple[Document, float]]:
        """
        Complete retrieval pipeline:
        1. Hybrid search: 4k candidates from each method, merged with RRF
        2. Rerank the candidates with the cross-encoder and keep the top k
        With use_reranker=False, return the top k by RRF score instead
        (used by the benchmark to measure what the reranker adds).
        """
        candidates = self.hybrid_search(query, k=k * 4)
        
        if not use_reranker:
            return [(c['document'], c['rrf_score']) for c in candidates[:k]]
        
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