# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/app \
    DATA_DIR=/data

WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
COPY evals ./evals
RUN pip install --upgrade pip && pip install .

# Cache Chroma's local embedding model in the image so pods start without downloading it.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warmup'])"

# OpenShift runs containers with a random UID in group 0, so make app and data group-writable.
RUN mkdir -p /data && chgrp -R 0 /app /data && chmod -R g=u /app /data
USER 1001

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
