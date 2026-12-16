
# ingestion.py
import os
import re
from html.parser import HTMLParser
from typing import List
from langchain_community.document_loaders import TextLoader
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError
from app.ingestion import lab_values
from app.paths import CHROMA_DIR, RAW_DIR, UPLOADS_DIR
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.retrieval.retriever import EMBEDDING_MODEL, load_embeddings, write_index_model
from langchain_chroma import Chroma
import tiktoken
from pathlib import Path
import logging
import torch

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HealthcareDocumentIngestor:
    def __init__(self, persist_directory: str = str(CHROMA_DIR), embeddings=None, embedding_model: str = None,
                 chunk_size: int = 800, chunk_overlap: int = 100):
        self.persist_directory = persist_directory
        
        # Detect GPU automatically
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer for accurate counting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # The embedding model (EMBEDDING_MODEL in .env, bge-small by default).
        # The web app passes in the retriever's model so it is loaded only once.
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        self.embeddings = embeddings if embeddings is not None else load_embeddings(self.embedding_model, self.device)
        
        # Chunks of at most 800 tokens, with 100 tokens of overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self.num_tokens_from_string,
            separators=["\n## ", "\n### ", "\n#### ", "\n", ". ", "! ", "? ", ", ", " ", ""]
        )
        
        logger.info(f"Chunk size: {chunk_size} tokens, Overlap: {chunk_overlap} tokens")
    
    def num_tokens_from_string(self, text: str) -> int:
        """Returns the number of tokens in a text string."""
        try:
            return len(self.tokenizer.encode(text))
        except:
            return len(text) // 4
    
    @staticmethod
    def read_text_file(file_path: str) -> str:
        """Read a text file in UTF-8, in UTF-16 (Notepad's "Unicode", recognised by its
        first two bytes), or in the Windows encoding (cp1252) that Notepad often uses.
        latin-1 is the last resort: it can read any bytes."""
        with open(file_path, 'rb') as f:
            data = f.read()
        if data.startswith((b'\xff\xfe', b'\xfe\xff')):
            return data.decode('utf-16', errors='replace')
        for encoding in ('utf-8-sig', 'cp1252', 'latin-1'):  # utf-8-sig also removes a BOM
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
    
    # A picture written out as letters (base64), as some exports put it into the text:
    # as a data: address, as one very long "word", or as many equally long lines
    PICTURE = re.compile(
        r'!?\[[^\[\]\n]*\]\(\s*data:[^()\[\]\s]*\s*\)'
        r'|data:[\w.+-]+/[\w.+-]+(?:;[\w=.-]+)*;base64,[A-Za-z0-9+/=]+'
        r'|(?<![^\s"\'(,>])(?P<letters>[A-Za-z0-9+/]{200,}={0,2}|(?:[A-Za-z0-9+/]{60,}\r?\n){4,}[A-Za-z0-9+/]*={0,2})(?![A-Za-z0-9+/])')
    # Invisible "the word may be split here" marks
    SPLIT_MARKS = re.compile(r'(?:_xFFFE_|\u00ad|\ufffe)\n?')
    EMPTY_SECTION = re.compile(r'^(#{2,6}) [^\n]*\n\s*(?=\1 |\Z)', re.MULTILINE)

    @classmethod
    def clean_text(cls, text: str) -> str:
        """Remove what is not text. Until December 2026, 417 of the 479 chunks of the built-in
        documents were pieces of 5 pictures. Split marks go too: "Svetov_xFFFE_ne" could not
        be found by searching for "Svetovne"."""
        def drop(m):
            letters = m.group('letters')
            # base64 mixes capitals, small letters and digits; a protein or DNA sequence doesn't
            if letters and not all(re.search(kind, letters) for kind in ('[A-Z]', '[a-z]', '[0-9]')):
                return letters
            return ''
        cleaned = cls.PICTURE.sub(drop, text)
        if cleaned != text:
            cleaned = cls.EMPTY_SECTION.sub('', cleaned)    # "## Page 17" that held only the picture
        return cls.SPLIT_MARKS.sub('', cleaned)
    
    @staticmethod
    def html_to_text(html: str) -> str:
        """Visible text of an HTML page: tags are removed, the contents of
        <script>, <style> and <head> are skipped, and block elements such as
        headings, paragraphs and list items start on a new line. Table cells are
        separated by a space, so "Hemoglobin" and "10.8" don't become one word."""
        class TextExtractor(HTMLParser):
            SKIP = {'script', 'style', 'head', 'noscript'}
            BLOCK = {'p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article', 'table',
                     'ul', 'ol', 'dl', 'dt', 'dd', 'pre', 'blockquote', 'hr', 'option', 'caption', 'figcaption',
                     'main', 'header', 'footer', 'nav', 'aside', 'form', 'address', 'details', 'summary'}
            def __init__(self):
                super().__init__()
                self.parts, self.skipping = [], 0
            def handle_starttag(self, tag, attrs):
                if tag == 'body':
                    self.skipping = 0       # HTML allows leaving out </head>
                elif tag in self.SKIP:
                    self.skipping += 1
                elif tag in ('td', 'th'):
                    self.parts.append(' ')
                elif tag in self.BLOCK:
                    self.parts.append('\n')
            def handle_endtag(self, tag):
                if tag in self.SKIP and self.skipping:
                    self.skipping -= 1
                elif tag in self.BLOCK:
                    self.parts.append('\n')
            def handle_data(self, data):
                if not self.skipping:
                    self.parts.append(data)
        parser = TextExtractor()
        parser.feed(html)
        parser.close()      # hands over text still waiting at the end, e.g. after an "&"
        text = ''.join(parser.parts)
        lines = (re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines())
        return '\n'.join(line for line in lines if line)
    
    @staticmethod
    def read_pdf(file_path: str) -> List[Document]:
        """Read a PDF page by page, keeping the page layout. Lab reports are
        tables: read in plain mode, a value can end up lines away from its test
        name and the column names can come last, so the model cannot tell the
        result from the reference range. Layout mode keeps each table row on
        one line ("FERRITIN 7.20 ng/mL 20 - 110"). Runs of spaces are collapsed
        so the padding does not waste tokens."""
        documents = []
        try:
            pages = list(PdfReader(file_path).pages)
        except FileNotDecryptedError:
            raise ValueError("it is protected with a password. Save a copy without the password and upload that")
        for number, page in enumerate(pages):
            try:
                text = page.extract_text(extraction_mode="layout")
            except Exception:  # unusual PDFs: fall back to plain mode
                text = page.extract_text() or ''
            lines = (re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines())
            text = '\n'.join(line for line in lines if line)
            documents.append(Document(page_content=text, metadata={"page": number}))
        return documents
    
    def load_file(self, file_path: str, display_name: str = None, uploaded: bool = False) -> List[Document]:
        """
        Load one PDF, Markdown, text or HTML file (HTML is converted to its visible text).
        display_name is the name shown as the source (uploads are stored with a
        prefix to keep names unique). Returns no documents if the file has no text,
        e.g. an empty file or a scanned PDF without a text layer.
        """
        extension = os.path.splitext(file_path)[1].lower()
        if extension == '.pdf':
            documents = self.read_pdf(file_path)
            source_type = 'pdf'
        elif extension == '.html':
            documents = [Document(page_content=self.html_to_text(self.read_text_file(file_path)))]
            source_type = 'html'
        elif extension in ('.md', '.txt'):
            documents = [Document(page_content=self.read_text_file(file_path))]
            source_type = 'markdown' if extension == '.md' else 'text'
        else:
            raise ValueError(f"Unsupported file type: {extension}")
        
        for doc in documents:
            doc.page_content = self.clean_text(doc.page_content)
        documents = [doc for doc in documents if doc.page_content.strip()]
        documents = self.add_lab_results(documents, display_name or os.path.basename(file_path))
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["source_file"] = display_name or os.path.basename(file_path)
            doc.metadata["source_type"] = 'upload' if uploaded else source_type
            if uploaded:
                doc.metadata["uploaded"] = True
        return documents
    
    @staticmethod
    def add_lab_results(documents: List[Document], source_name: str) -> List[Document]:
        """If the file is a lab report, rewrite each result row with its status
        (LOW / HIGH / within the range, worked out in code, not by the LLM) and
        add one summary passage listing every result. Other files are unchanged."""
        results = []
        for doc in documents:
            doc.page_content, found = lab_values.annotate_text(doc.page_content)
            results.extend(found)
        summary = lab_values.summary(results, source_name)
        if summary:
            documents.append(Document(page_content=summary, metadata={"page": 0, "lab_summary": True}))
        return documents
    
    @staticmethod
    def upload_display_name(stored_name: str) -> str:
        """Uploads are stored as '<12-character id>_<original name>'; return the original name."""
        prefix, sep, rest = stored_name.partition('_')
        return rest if sep and len(prefix) == 12 else stored_name
    
    def collect_documents(self, raw_directory: str, uploads_directory: str = str(UPLOADS_DIR)) -> List[Document]:
        """All documents to index: the Markdown files in app/data/raw plus every
        file uploaded through the web app (kept in app/data/uploads)."""
        documents = self.load_markdown_files(raw_directory)
        
        if os.path.isdir(uploads_directory):
            for name in sorted(os.listdir(uploads_directory)):
                file_path = os.path.join(uploads_directory, name)
                try:
                    documents.extend(self.load_file(file_path, display_name=self.upload_display_name(name), uploaded=True))
                except Exception as e:
                    logger.error(f"  Could not load uploaded file {name}: {e}")
        return documents
    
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
                    doc.page_content = self.clean_text(doc.page_content)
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
        
        # Create vectorstore (ChromaDB saves to disk by itself)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        # Record which model built the index
        write_index_model(self.persist_directory, self.embedding_model)
        logger.info(f"✅ Successfully stored embeddings in {self.persist_directory} ({self.embedding_model})")
        
        return vectorstore
    
    def clear_index(self):
        """Delete the stored index, so a re-run rebuilds
        the index from scratch instead of adding a second copy of everything."""
        if os.path.exists(self.persist_directory):
            Chroma(persist_directory=self.persist_directory, embedding_function=self.embeddings).delete_collection()
            logger.info(f"Cleared the existing index in {self.persist_directory}")
    
    def process_directory(self, directory_path: str) -> Chroma:
        """Complete pipeline: load, chunk, ingest"""
        logger.info("="*60)
        logger.info("STARTING DOCUMENT INGESTION")
        logger.info("="*60)
        
        # Load documents (app/data/raw plus files uploaded through the web app)
        documents = self.collect_documents(directory_path)
        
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
    ingestor = HealthcareDocumentIngestor(persist_directory=str(CHROMA_DIR))
    
    # Process all markdown files in app/data/raw
    vectorstore = ingestor.process_directory(str(RAW_DIR))
    
    if vectorstore:
        # Test retrieval with a sample question
        test_query = "What is the significance of positive Babinski sign with muscle atrophy?"
        logger.info(f"\n🔍 Testing retrieval with query: '{test_query}'")
        
        # Retrieve relevant chunks
        results = vectorstore.similarity_search_with_score(test_query, k=3)
        
        logger.info("\nTop 3 results:")
        for i, (doc, score) in enumerate(results):
            logger.info(f"\n--- Result {i+1} (Score: {score:.4f}) ---")
            logger.info(f"Source: {doc.metadata.get('source_file', 'Unknown')}")
            logger.info(f"Content: {doc.page_content[:200]}...")


if __name__ == "__main__":
    main()