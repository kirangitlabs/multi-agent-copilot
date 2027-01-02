# Multi-Agent Research & Analytics Copilot

A financial research copilot for public-company analysis. Ask a question and a **LangGraph** agent routes it to **SEC 10-K document search (Qdrant hybrid RAG)**, **structured financial queries (read-only PostgreSQL Text-to-SQL)**, or **both in parallel**, then verifies citations with a critic before returning the answer.

```text
Question -> Router -> [RAG Agent (Qdrant) | SQL Agent (PostgreSQL)] -> Writer <-> Critic -> Cited Answer
```

## Quick Start

```bash
# 1. Configure environment (optional: set GEMINI_API_KEY for Gemini mode)
cp .env.example .env

# 2. Install locally
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. Start PostgreSQL, Qdrant, FastAPI & Web UI
docker compose up -d --build
```

Open **http://localhost:8000** for the web UI, or **http://localhost:8000/docs** for the API docs.

> Without `GEMINI_API_KEY`, the app runs in deterministic fallback mode (`LLM_PROVIDER=auto`).

### Load Data (optional, for full live queries)

```bash
# Set SEC_USER_AGENT="YourName your.email@example.com" in .env first
python scripts/download_data.py
python scripts/run_etl.py
python scripts/run_ingest.py
```

### Ask a Question

```bash
python scripts/ask.py "Compare the 2025 net profit margins of AAPL and MSFT and explain from their 10-Ks."
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Liveness check & active LLM provider |
| `GET` | `/ready` | Dependency check (`200` ready, `503` unready) |
| `GET` | `/companies` | Tracked companies from PostgreSQL |
| `GET` | `/metrics` | Saved reports from `results/*.json` |
| `POST` | `/ask` | Run the multi-agent workflow |

## Project Structure

```text
.
├── src/copilot/
│   ├── config.py        # Settings (.env)
│   ├── common.py        # Shared helpers
│   ├── llm.py           # Gemini / fallback provider
│   ├── data/            # SEC EDGAR & yfinance clients
│   ├── etl/             # PySpark ETL & PostgreSQL loader
│   ├── ingest/          # 10-K HTML parser, chunker & Qdrant store
│   ├── tools/           # RAG search & read-only SQL engine
│   ├── agents/          # LangGraph workflow (router, nodes, critic)
│   ├── api/             # FastAPI app, service & static web UI
│   ├── eval/            # Benchmark & SQL safety evaluation
│   └── ml/              # LoRA router dataset & trainer
├── scripts/             # CLI entry points
├── tests/               # Pytest suite
├── docs/data_card.md    # Dataset schema & 30 benchmark questions
├── results/             # Reproducible JSON metrics
├── docker/Dockerfile    # Multi-stage API image
├── k8s/                 # Kubernetes manifests
├── docker-compose.yml   # Local stack
├── .github/workflows/   # CI (ruff, mypy, pytest, docker build)
└── pyproject.toml       # Package & tool config
```

## Results (from `results/*.json`)

| Metric | Value | Source |
|---|---|---|
| 10-K filings / indexed chunks | 24 / 24 passed (`6,914` chunks) | `results/ingest_report.json` |
| PostgreSQL rows (`companies` / `financials` / `stock_prices`) | `10` / `30` / `7,520` | `results/etl_report.json` |
| Retrieval smoke test (`section hits@5`) | `5 / 8` | `results/retrieval_check.json` |
| Rule router accuracy (in-repo benchmark) | `30 / 30` (`100.0%`) | `results/eval_report.json` |
| Adversarial SQL blocked / valid passed | `10 / 10` / `5 / 5` | `results/eval_report.json` |
| Ragas LLM judge | `skipped` (no `GEMINI_API_KEY`) | `results/eval_report.json` |
| LoRA router (`Qwen/Qwen2.5-0.5B-Instruct`) | `dry_run_validated` (`24` train / `6` val) | `results/lora_report.json` |

## Testing & Checks

```bash
ruff check src tests scripts
ruff format --check src tests scripts
mypy src
pytest -m "not integration"
python scripts/run_eval.py
```

For full integration tests (requires populated Postgres & Qdrant), run `pytest`.
For LoRA GPU training, install `pip install -e ".[ml]"` and run `python scripts/train_router_lora.py --train`.
