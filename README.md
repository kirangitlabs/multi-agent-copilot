# Multi-Agent Research and Analytics Copilot

A portfolio project implementing a **Multi-Agent Research and Analytics Copilot** for **public-company financial analysis**. A user asks a question; a LangGraph agent routes between document search (RAG over Qdrant), database querying (text-to-SQL over PostgreSQL), or both; a critic verifies the draft; and a writer returns a cited answer.

## Architecture & Stack
- **Language & Core**: Python 3.11+ (`src/` layout, `pyproject.toml`, `pytest`)
- **Orchestration & Agents**: LangGraph, LangChain, LangSmith (later phases)
- **Data Stores**: PostgreSQL 16 + Qdrant (via Docker Compose)
- **ETL & Ingestion**: PySpark, `psycopg`, `BeautifulSoup` (`lxml`), `langchain-text-splitters`, `fastembed` (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`)
- **ML / Fine-Tuning / Eval / Infra**: PyTorch, Hugging Face (LoRA/PEFT), Ragas, FastAPI, Docker, Kubernetes, GitHub Actions, AWS (later phases)

## Phase 1: Project Scaffolding, Infrastructure & Data Acquisition
1. Copy `.env.example` to `.env` and set `SEC_USER_AGENT="YourName your.email@example.com"`:
   ```bash
   cp .env.example .env
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```
3. Start PostgreSQL and Qdrant:
   ```bash
   docker compose up -d
   docker compose ps
   ```
4. Download the domain dataset and generate the data card:
   ```bash
   python scripts/download_data.py
   python scripts/generate_data_card.py
   ```

### Dataset Summary (from `results/data_manifest.json`)
| Asset | Source | Count |
|---|---|---|
| 10-K HTML Filings | SEC EDGAR Submissions & Archives | 24 files |
| `companies.csv` | `yfinance` | 10 rows |
| `financials.csv` | SEC XBRL `companyfacts` | 30 rows |
| `stock_prices.csv` | `yfinance` | 7,520 rows |

See [`docs/data_card.md`](docs/data_card.md) for full schemas, fiscal year alignment notes, and 30 benchmark questions (10 docs-only, 10 SQL-only, 10 hybrid).

---

## Phase 2: PySpark ETL, PostgreSQL & Qdrant Hybrid Ingestion

> **Note on PySpark:** The structured dataset here is small (~7.5k rows); PySpark is used intentionally to demonstrate a production-style, schema-enforced ETL pattern with explicit drop/dedup auditing.

### What Runs in Phase 2
- **PySpark ETL (`scripts/run_etl.py`)**: Cleans `companies.csv`, `financials.csv`, and `stock_prices.csv`, casts `fiscal_year` to `INTEGER` and money/price columns to `NUMERIC`/`BIGINT`, enforces referential integrity and positive price checks, logs any dropped/deduplicated rows to `results/etl_report.json`, and idempotently upserts into PostgreSQL. Also provisions the hardened read-only `copilot_ro` role (`SELECT`-only, `default_transaction_read_only=on`, `statement_timeout=10s`).
- **10-K HTML Ingestion (`scripts/run_ingest.py`)**: Strips XBRL headers and dense financial tables, extracts `Item 1`, `Item 1A`, `Item 7`, and `Item 7A` (with bank/non-standard cross-reference heading fallbacks), validates minimum section lengths per filing before indexing, chunks with deterministic UUID5 IDs (`ticker:fiscal_year:section:chunk_index`), deletes stale points per filing, and upserts `BAAI/bge-small-en-v1.5` (dense) + `Qdrant/bm25` (`Modifier.IDF` sparse) vectors with payload indexes (`ticker`, `fiscal_year`, `section`).
- **Retrieval Check (`scripts/check_retrieval.py`)**: Runs 8 fixed hybrid queries and saves results to `results/retrieval_check.json`.

### Measured Phase 2 Metrics (from `results/*.json`)
| Metric | Measured Value | Source |
|---|---|---|
| PostgreSQL `companies` rows | 10 | `results/etl_report.json` |
| PostgreSQL `financials` rows | 30 | `results/etl_report.json` |
| PostgreSQL `stock_prices` rows | 7,520 | `results/etl_report.json` |
| 10-K HTML filings parsed & validated | 24 / 24 passed | `results/ingest_report.json` |
| Qdrant indexed chunks (`sec_10k_chunks`) | 6,914 | `results/ingest_report.json` |
| CPU embed + upsert time | 401.23s | `results/ingest_report.json` |
| Fixed retrieval check (`section hits@5`) | 5 / 8 (8/8 ticker filter match) | `results/retrieval_check.json` |

### Run Phase 2
```bash
python scripts/run_etl.py
python scripts/run_ingest.py
python scripts/check_retrieval.py

# Unit tests only (no Docker required)
pytest -m "not integration"

# Full suite (requires Postgres & Qdrant running)
pytest
```
