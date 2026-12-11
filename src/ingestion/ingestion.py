
# ingestion.py
import os
import re
from typing import List
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import tiktoken
from pathlib import Path
import logging
import torch

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HealthcareDocumentIngestor:
    def __init__(self, persist_directory: str = "./chroma_db", embeddings=None):
        self.persist_directory = persist_directory
        
        # Detect GPU automatically
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer for accurate counting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Use a biomedical embedding model optimized for healthcare.
        # The web app passes in the retriever's model so it is loaded only once.
        if embeddings is not None:
            self.embeddings = embeddings
        else:
            logger.info("Loading embedding model...")
            self.embeddings = HuggingFaceEmbeddings(
                model_name="pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb",
                model_kwargs={'device': self.device},
                encode_kwargs={'normalize_embeddings': True}
            )
        
        # Chunking strategy: 500-800 tokens with 100 token overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            length_function=self.num_tokens_from_string,
            separators=["\n## ", "\n### ", "\n#### ", "\n", ". ", "! ", "? ", ", ", " ", ""]
        )
        
        logger.info(f"Chunk size: 800 tokens, Overlap: 100 tokens")
    
    def num_tokens_from_string(self, text: str) -> int:
        """Returns the number of tokens in a text string."""
        try:
            return len(self.tokenizer.encode(text))
        except:
            return len(text) // 4
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load and split PDF documents"""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # Add source metadata
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["source_file"] = os.path.basename(file_path)
            doc.metadata["source_type"] = "pdf"
        
        return self.text_splitter.split_documents(documents)
    
    def load_markdown(self, file_path: str) -> List[Document]:
        """Load and split markdown files"""
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["source_file"] = os.path.basename(file_path)
            doc.metadata["source_type"] = "markdown"
        
        return self.text_splitter.split_documents(documents)
    
    def load_text(self, file_path: str) -> List[Document]:
        """Load and split text files (for uploads)"""
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["source_file"] = os.path.basename(file_path)
            doc.metadata["source_type"] = "upload"  # Mark as uploaded
            doc.metadata["uploaded"] = True
        
        return self.text_splitter.split_documents(documents)
    
    def load_webpage(self, url: str) -> List[Document]:
        """Load and split webpages"""
        from langchain_community.document_loaders import WebBaseLoader
        loader = WebBaseLoader(url)
        documents = loader.load()
        
        for doc in documents:
            doc.metadata["source"] = url
            doc.metadata["source_file"] = url
            doc.metadata["source_type"] = "webpage"
        
        return self.text_splitter.split_documents(documents)
    
    def load_markdown_files(self, directory_path: str) -> List[Document]:
        """Load all markdown files from a directory"""
        logger.info(f"Loading markdown files from {directory_path}")
        
        if not os.path.exists(directory_path):
            logger.warning(f"Directory {directory_path} does not exist")
            return []
        
        documents = []
        md_files = list(Path(directory_path).glob("*.md"))
        
        logger.info(f"Found {len(md_files)} markdown files")
        
        for md_file in md_files:
            try:
                loader = TextLoader(str(md_file), encoding='utf-8')
                docs = loader.load()
                
                for doc in docs:
                    doc.metadata["source_file"] = md_file.name
                    doc.metadata["source_type"] = "markdown"
                
                documents.extend(docs)
                logger.info(f"  Loaded: {md_file.name}")
                
            except Exception as e:
                logger.error(f"  Error loading {md_file.name}: {e}")
        
        logger.info(f"Total documents loaded: {len(documents)}")
        return documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        if not documents:
            logger.warning("No documents to chunk")
            return []
        
        logger.info(f"Chunking {len(documents)} documents")
        chunks = self.remove_duplicate_chunks(self.text_splitter.split_documents(documents))
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_size_tokens"] = self.num_tokens_from_string(chunk.page_content)
        
        logger.info(f"Created {len(chunks)} chunks")
        
        if chunks:
            chunk_sizes = [chunk.metadata["chunk_size_tokens"] for chunk in chunks]
            logger.info(f"Chunk size - Min: {min(chunk_sizes)}, Max: {max(chunk_sizes)}, Avg: {sum(chunk_sizes)/len(chunk_sizes):.0f}")
        
        return chunks
    
    @staticmethod
    def remove_duplicate_chunks(chunks: List[Document]) -> List[Document]:
        """Drop chunks whose body text was already seen, even if they come from
        a different file. Heading lines (starting with #) are ignored, because
        two copies of the same document can have different headings."""
        seen = set()
        unique = []
        for chunk in chunks:
            body = re.sub(r"^#.*$", "", chunk.page_content, flags=re.MULTILINE)
            key = re.sub(r"\s+", " ", body).strip().lower()
            if key in seen:
                logger.info(f"  Skipping duplicate chunk from {chunk.metadata.get('source_file', 'unknown')}")
                continue
            seen.add(key)
            unique.append(chunk)
        if len(unique) < len(chunks):
            logger.info(f"Removed {len(chunks) - len(unique)} duplicate chunks")
        return unique
    
    def ingest_documents(self, chunks: List[Document]) -> Chroma:
        """Store chunks in vector database"""
        if not chunks:
            logger.error("No chunks to ingest")
            return None
        
        logger.info(f"Ingesting {len(chunks)} chunks into ChromaDB")
        
        # Create vectorstore
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        # Persist to disk
        vectorstore.persist()
        logger.info(f"✅ Successfully stored embeddings in {self.persist_directory}")
        
        return vectorstore
    
    def clear_index(self, bm25_index_path: str = "./bm25_index.pkl"):
        """Delete the stored index and the BM25 file, so a re-run rebuilds
        the index from scratch instead of adding a second copy of everything."""
        if os.path.exists(self.persist_directory):
            Chroma(persist_directory=self.persist_directory, embedding_function=self.embeddings).delete_collection()
            logger.info(f"Cleared the existing index in {self.persist_directory}")
        if os.path.exists(bm25_index_path):
            os.remove(bm25_index_path)
            logger.info(f"Deleted {bm25_index_path} (it will be rebuilt on the next app start)")
    
    def process_directory(self, directory_path: str) -> Chroma:
        """Complete pipeline: load, chunk, ingest"""
        logger.info("="*60)
        logger.info("STARTING DOCUMENT INGESTION")
        logger.info("="*60)
        
        # Load documents
        documents = self.load_markdown_files(directory_path)
        
        if not documents:
            logger.error("No documents found")
            return None
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Start from an empty index so re-running doesn't duplicate everything
        self.clear_index()
        
        # Ingest to vectorstore
        vectorstore = self.ingest_documents(chunks)
        
        logger.info("="*60)
        logger.info("✅ INGESTION COMPLETE")
        logger.info("="*60)
        
        return vectorstore


def main():
    """Main execution function"""
    ingestor = HealthcareDocumentIngestor(persist_directory="./chroma_db")
    
    # Process all markdown files in data/raw
    vectorstore = ingestor.process_directory("data/raw")
    
    if vectorstore:
        # Test retrieval with a sample question
        test_query = "What is the significance of positive Babinski sign with muscle atrophy?"
        logger.info(f"\n🔍 Testing retrieval with query: '{test_query}'")
        
        # Retrieve relevant chunks
        results = vectorstore.similarity_search_with_score(test_query, k=3)
        
        logger.info(f"\nTop 3 results:")
        for i, (doc, score) in enumerate(results):
            logger.info(f"\n--- Result {i+1} (Score: {score:.4f}) ---")
            logger.info(f"Source: {doc.metadata.get('source_file', 'Unknown')}")
            logger.info(f"Content: {doc.page_content[:200]}...")


if __name__ == "__main__":
    main()