# Healthcare RAG System

A retrieval system for medical documents. Ask a medical question and it finds and ranks the most relevant passages from a set of medical documents, using hybrid search (BM25 + vector) and cross-encoder reranking, with the source document shown for each result. Built with Flask, LangChain and ChromaDB.

**Current status:** this is the retrieval half of a RAG pipeline. The app returns ranked source passages; generating a written answer with an LLM is not built yet (see Limitations and next steps).

---

## Features

- **Hybrid Search**: BM25 keyword search + semantic vector search (BioBERT embeddings)
- **Cross-Encoder Reranking**: candidates are rescored with `ms-marco-MiniLM-L-6-v2`; the final score is a weighted mix (70% cross-encoder, 15% BM25, 15% vector)
- **Document Upload**: PDF, Markdown and TXT files (HTML is accepted but read as plain text)
- **Source Citations**: every result shows the document it came from
- **Retrieval Evaluation Page**: checks whether the expected passage is retrieved for questions from the evaluation set
- **Runs Locally**: no data is sent to external APIs
- **CPU or GPU**: uses an NVIDIA GPU (CUDA) automatically if one is available, otherwise runs on CPU. Developed on an RTX 4050.

---

## What I built

- **Ingestion pipeline** (`src/ingestion/ingestion.py`): loads Markdown, TXT and PDF files, splits them into 800-token chunks with 100-token overlap, embeds them with BioBERT and stores them in ChromaDB.
- **Hybrid retriever** (`src/retrieval/retriever.py`): runs vector search and BM25 keyword search in parallel, merges the candidates, and reranks them with a cross-encoder.
- **Web app** (`src/web/app.py`, `web/`): a Flask interface to ask questions, upload new documents, and view evaluation results.
- **Evaluation script** (`src/evaluation/evaluate_rag.py`): checks whether the expected passage is retrieved for each question in a labelled set and saves the results to `eval_results/`.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        A[Documents<br/>data/raw + uploads] --> B[Chunking<br/>800 tokens, 100 overlap]
        B --> C[BioBERT embeddings]
        C --> D[(ChromaDB)]
        D --> E[(BM25 index<br/>built on first run)]
    end
    subgraph Query
        Q[Question] --> V[Vector search]
        Q --> K[BM25 search]
        D --> V
        E --> K
        V --> M[Merge candidates]
        K --> M
        M --> R[Cross-encoder rerank<br/>70% cross-encoder<br/>15% BM25, 15% vector]
        R --> O[Top k passages<br/>with sources]
    end
```

For each question, both searches return up to 4k candidates (20 each for the default k = 5). The reranker scores every candidate against the question and the top k are shown.

---

## System Interface

### Clinical Knowledge Search
<img src="images/home_page.png" width="900"/>

### Upload Medical Documents
<img src="images/upload_page.png" width="900"/>

### Retrieval Evaluation Dashboard
<img src="images/evaluation.png" width="900"/>

---

## Technology Stack

- **Backend:** Flask + LangChain
- **Embeddings:** BioBERT (`pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb`)
- **Vector Store:** ChromaDB
- **Search:** BM25 + vector hybrid
- **Reranking:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Frontend:** Bootstrap 5, HTML5, CSS, JavaScript
- **Hardware:** CPU, or NVIDIA GPU with CUDA (optional)
- **Evaluation:** retrieval hit rate on a labelled question set (`src/evaluation/evaluate_rag.py`)

---

## Dataset

### RAGCare-QA Medical Dataset

- **Size:** 420 medical Q&A pairs (a 99-question subset is used for evaluation)
- **Specialties:** Cardiology, Neurology, Endocrinology, Oncology, Gastroenterology
- **Format:** Question, Answer, Context, Source citation
- **Complexity:** Basic, Intermediate, Advanced levels

**Source:**  
https://huggingface.co/datasets/ChatMED-Project/RAGCare-QA

The searchable document collection is the 44 source documents in `data/raw/`.

---

## Results

Latest saved evaluation run (`eval_results/latest_summary.json`, March 2026):

| Metric | Value |
|---|---|
| Questions evaluated | 10 |
| Expected passage retrieved | 5 of 10 (50%) |

This is a small sample, so treat it as a first check rather than a benchmark.

---

## Limitations and next steps

- **No answer generation yet.** The app returns ranked passages, not a written answer. Next: add an LLM step (local via Ollama, or an API model).
- **Small evaluation.** Results above come from 10 questions. Next: run the full 99-question set and compare hit rate and MRR with and without the reranker.
- **Not deployed.** It runs locally only. Next: Docker setup and a hosted demo.
- **Generated files are not in the repo.** `chroma_db/` and `bm25_index.pkl` are built locally by the setup steps below.

---

# Installation

## Prerequisites
- Python 3.9+
- pip
- Git
- Optional: an NVIDIA GPU with CUDA for faster embeddings (CPU works)

---

## Setup Steps

```bash
# 1. Clone the repository
git clone https://github.com/snehaljoshi2004/HealthRAG-System.git
cd HealthRAG-System

# 2. Create and activate a virtual environment
# Windows:
python -m venv venv
venv\Scripts\activate
# Linux/Mac:
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements/requirements.txt

# 4. Build the vector database from the documents in data/raw
#    (creates chroma_db/; takes a few minutes on CPU)
python -m src.ingestion.ingestion

# 5. Run the application
#    (on the first run it also builds bm25_index.pkl from chroma_db/)
python -m src.web.app

```
---

## Access the web interface:

http://localhost:5000

---

# Usage Guide

## Ask Questions
- Navigate to home page
- Type medical question
- Select number of results (3/5/10)
- Click Ask Question
- View the ranked passages with confidence scores and sources

## Upload Documents
- Click Upload in navigation
- Drag & drop files or click to browse
- Supported formats: PDF, MD, TXT, HTML
- Files processed in real-time
- Uploaded docs marked with badges in results

## View Evaluation
- Click Evaluate in navigation
- See how often the expected passage was retrieved
- Check performance by complexity level
- See the average confidence score of the top result

## Use Example Questions
- Click any example question on home page
- Question auto-fills in search box
- Modify and ask your own version
