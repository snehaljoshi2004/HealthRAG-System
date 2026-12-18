# HealthRAG in a container (CPU only). Build and run it from the top folder:
#   docker compose -f app/docker-compose.yml up --build
#
# Steps are ordered from "changes rarely" to "changes often": Docker redoes only the first
# changed step and the ones after it, so editing a web page doesn't download PyTorch again.

FROM python:3.11-slim

# Run as a normal user, not root
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /project/app && chown -R appuser:appuser /project
WORKDIR /project

# PYTHONUNBUFFERED: show log lines at once. TIKTOKEN_CACHE_DIR: keep the tokenizer file in the
# image. HOST: accept connections from outside the container. LLM_BASE_URL: inside a container
# "localhost" is the container itself; host.docker.internal is your computer, where Ollama runs.
ENV PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/home/appuser/.cache/tiktoken \
    HOST=0.0.0.0 \
    PORT=5000 \
    LLM_BASE_URL=http://host.docker.internal:11434/v1

# 1. Packages. PyTorch first, from its CPU index: the normal Linux build adds several GB for GPUs
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r app/requirements.txt

USER appuser

# 2. The embedding model and the tokenizer, so starting the app downloads nothing
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')" \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# 3. The search index, built here from app/data/raw (never copied from your computer, whose
#    index can contain your uploads). "test -f" stops the build if no index was made.
COPY --chown=appuser:appuser app/__init__.py app/paths.py app/settings.py app/
COPY --chown=appuser:appuser app/retrieval app/retrieval
COPY --chown=appuser:appuser app/ingestion app/ingestion
COPY --chown=appuser:appuser app/data/raw app/data/raw
RUN mkdir -p app/data/uploads \
    && python -m app.ingestion.ingestion \
    && test -f app/chroma_db/embedding_model.txt

# 4. The rest of the app, and the numbers shown on the Evaluation page
COPY --chown=appuser:appuser app/evaluation/results/benchmark_summary.json app/evaluation/results/
COPY --chown=appuser:appuser app/generation app/generation
COPY --chown=appuser:appuser app/web app/web

EXPOSE 5000

# At each start:
# - "localhost" in app/.env (right when running with Python) is changed to your computer's address
# - the index in the image holds only the built-in documents, so it is built again if there are
#   uploads, or if app/.env chooses another embedding model
CMD ["sh", "-c", "\
    export LLM_BASE_URL=$(echo \"${LLM_BASE_URL:-http://localhost:11434/v1}\" | sed -E 's#//(localhost|127\\.0\\.0\\.1)#//host.docker.internal#'); \
    if [ -n \"$(ls -A app/data/uploads)\" ] || [ -n \"$EMBEDDING_MODEL\" ]; then \
        echo 'Building the index with your uploads ...'; python -m app.ingestion.ingestion || exit 1; \
    fi; \
    exec python -m app.web.app"]
