"""Where the app keeps its files.

Every path is built from this folder (app/), so the app, the evaluation tools and
the scripts find their files from any working directory."""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

ENV_FILE = APP_DIR / ".env"                       # settings (see Settings in the README)
CHROMA_DIR = APP_DIR / "chroma_db"                # vector index, built by app.ingestion.ingestion
BM25_PATH = APP_DIR / "bm25_index.pkl"            # keyword index, built on the first run

DATA_DIR = APP_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                        # the built-in documents
UPLOADS_DIR = DATA_DIR / "uploads"                # files uploaded through the web app
EVAL_DATA_DIR = DATA_DIR / "evaluation"           # the benchmark questions

RESULTS_DIR = APP_DIR / "evaluation" / "results"  # output of the evaluation tools
