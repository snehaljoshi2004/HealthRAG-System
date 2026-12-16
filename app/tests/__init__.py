"""Runs before the tests: they must give the same result on every computer, so your own
settings (app/.env or environment variables) are left out."""
import os

from app import paths

SETTINGS = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_MAX_RETRIES", "LLM_MAX_PASSAGE_CHARS", "SKIP_ANSWER_CHECK",
            "EMBEDDING_MODEL", "EMBEDDING_QUERY_INSTRUCTION", "USE_RERANKER",
            "FLASK_SECRET_KEY", "FLASK_DEBUG", "HOST", "PORT", "DEMO_MODE")

for name in SETTINGS:
    os.environ.pop(name, None)
paths.ENV_FILE = paths.APP_DIR / "tests" / "no.env"     # doesn't exist
