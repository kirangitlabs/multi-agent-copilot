# Multi-stage Dockerfile for the Multi-Agent Research & Analytics Copilot API
FROM python:3.12-slim AS builder

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
COPY results ./results

# Install runtime dependencies needed by the API service (excluding heavy PySpark JVM runtime)
RUN pip install --upgrade pip && \
    pip install --no-deps -e . && \
    pip install \
      "fastapi>=0.115.0" \
      "uvicorn[standard]>=0.30.0" \
      "pydantic>=2.7.0" \
      "pydantic-settings>=2.3.0" \
      "python-dotenv>=1.0.1" \
      "psycopg[binary]>=3.2.0" \
      "qdrant-client>=1.10.0" \
      "fastembed>=0.3.0" \
      "langchain-core>=0.3.0" \
      "langgraph>=0.2.0" \
      "langchain-google-genai>=2.0.0" \
      "langchain-text-splitters>=0.2.0" \
      "beautifulsoup4>=4.12.3" \
      "lxml>=5.2.0" \
      "sqlparse>=0.5.0" \
      "httpx>=0.27.0"

FROM python:3.12-slim AS runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder /usr/local /usr/local
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser docs ./docs
COPY --chown=appuser:appuser results ./results

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "copilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
