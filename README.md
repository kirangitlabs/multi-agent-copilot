# Multi-Agent Research and Analytics Copilot

A portfolio project implementing a **Multi-Agent Research and Analytics Copilot** for **public-company financial analysis**. A user asks a question via web UI, FastAPI, or CLI; a **LangGraph** workflow routes between **Qdrant hybrid RAG** (SEC EDGAR 10-K HTML filings), **read-only PostgreSQL Text-to-SQL** (SEC XBRL `companyfacts` + `yfinance` market data), or **both in parallel**; a **critic** verifies grounding and citations; and a **writer** returns a cited answer with full provenance.

See [`docs/architecture.md`](docs/architecture.md) for the Mermaid architecture diagram and design decisions, and [`docs/aws_deploy.md`](docs/aws_deploy.md) for AWS deployment instructions.

---

## Architecture & Stack
- **Language & Core**: Python 3.11+ (`src/` layout, `pyproject.toml`, `pytest`, `ruff`, `ruff format`, strict `mypy`)
- **Orchestration & Agents**: LangGraph (`StateGraph` with parallel fan-out + critic revision loop), LangChain, optional LangSmith tracing
- **LLM Provider**: Google Gemini free tier (`gemini-2.5-flash` via `langchain-google-genai`) when `GEMINI_API_KEY` is set, with an automatic deterministic fallback mode (`LLM_PROVIDER=auto`) so the app runs offline/keyless
- **Data Stores**: PostgreSQL 16 (hardened `copilot_ro` read-only role) + Qdrant (`BAAI/bge-small-en-v1.5` dense + `Qdrant/bm25` `Modifier.IDF` sparse with RRF fusion)
- **ETL & Ingestion**: PySpark, `psycopg`, `BeautifulSoup` (`lxml`), `langchain-text-splitters`, `fastembed`
- **API & Web UI**: FastAPI + Uvicorn + built-in single-page dark UI served at `/`
- **Eval & ML**: Benchmark evaluator (`results/eval_report.json`), optional Ragas integration, PyTorch + Hugging Face PEFT/LoRA router pipeline (`src/copilot/ml/`)
- **Infra & CI/CD**: Docker (multi-stage slim API Dockerfile), Docker Compose, Kubernetes manifests (`k8s/`), GitHub Actions CI (`.github/workflows/ci.yml`), AWS deployment guide (`docs/aws_deploy.md`)

---

## Quickstart

### 1. Configure Environment & Install
```bash
cp .env.example .env
# Edit .env:
#   SEC_USER_AGENT="YourName your.email@example.com"  (required only to re-download SEC data)
#   GEMINI_API_KEY="..."                               (optional; enables Gemini LLM mode)

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Start Services (PostgreSQL, Qdrant, FastAPI + Web UI)
```bash
docker compose up -d --build
docker compose ps
```
Open **`http://localhost:8000`** for the web UI, or **`http://localhost:8000/docs`** for OpenAPI/Swagger.

### 3. Populate Data (Optional — Required for Full Live Queries)
```bash
python scripts/download_data.py
python scripts/generate_data_card.py
python scripts/run_etl.py
python scripts/run_ingest.py
python scripts/check_retrieval.py
```

### 4. Ask Questions via CLI or API
```bash
# CLI
python scripts/ask.py "Compare the 2025 net profit margins of AAPL and MSFT and explain margin performance from their 10-Ks."

# HTTP API
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which company had the highest revenue growth percentage from 2024 to 2025?"}' | jq .
```

### API Endpoints
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Single-page Research Copilot web UI |
| `GET` | `/health` | Liveness check + active LLM provider (`gemini` or `fallback`) |
| `GET` | `/ready` | Dependency readiness check (`200` when PostgreSQL & Qdrant are ready, `503` when unready) |
| `GET` | `/companies` | Tracked public companies from PostgreSQL |
| `GET` | `/metrics` | Measured JSON reports loaded from `results/*.json` |
| `POST` | `/ask` | Run LangGraph workflow; returns cited answer, route, SQL table, chunks, critic verdict, and trace |

---

## Project Layout
```text
src/copilot/
  config.py             # Typed Pydantic settings (.env)
  common.py             # Shared UTC timestamps, JSON parsing/reporting, Qdrant store factory
  llm.py                # Gemini / deterministic fallback provider + LangSmith setup
  data/                 # SEC EDGAR & yfinance clients
  etl/                  # PySpark ETL & PostgreSQL schema / copilot_ro loader
  ingest/               # 10-K HTML parser, chunker, Qdrant hybrid store
  tools/                # RAGSearchTool, SafeSQLEngine (sqlparse guardrails), sql_templates.py
  agents/               # LangGraph StateGraph (router, nodes, formatting/critic, graph, state, prompts)
  api/                  # FastAPI app, service.py helpers, schemas, and static/index.html web UI
  eval/                 # Benchmark loader, routing eval, SQL safety suite, optional Ragas
  ml/                   # Stratified router dataset builder & LoRA/PEFT trainer
scripts/                # CLI scripts (download, etl, ingest, ask, eval, train_router_lora)
tests/                  # Pytest unit & integration suite
k8s/                    # Kubernetes Namespace, ConfigMap, Secret example, Deployment, Service/HPA, Ingress
docker/Dockerfile       # Multi-stage slim API image
.github/workflows/ci.yml# Ruff lint/format + strict mypy + pytest + eval + LoRA dry-run + Docker build CI
docs/                   # data_card.md, architecture.md, aws_deploy.md
results/                # Reproducible measured outputs (*.json)
```

---

## Measured Results (from `results/*.json`)

Every number below is produced by a runnable script in this repository and saved to `results/*.json`.

### Data, ETL & Ingestion (`data_manifest.json`, `etl_report.json`, `ingest_report.json`, `retrieval_check.json`)
| Metric | Measured Value | Source |
|---|---|---|
| 10-K HTML filings downloaded (manifest) | 30 files | `results/data_manifest.json` |
| PostgreSQL `companies` rows | 10 | `results/etl_report.json` |
| PostgreSQL `financials` rows | 30 | `results/etl_report.json` |
| PostgreSQL `stock_prices` rows | 7,520 | `results/etl_report.json` |
| 10-K HTML filings parsed & validated | 24 / 24 passed | `results/ingest_report.json` |
| Qdrant indexed chunks (`sec_10k_chunks`) | 6,914 | `results/ingest_report.json` |
| CPU embed + upsert time | 385.2s | `results/ingest_report.json` |
| Fixed retrieval check (`section hits@5`) | 5 / 8 | `results/retrieval_check.json` |

### Agent Routing, SQL Safety & LoRA Pipeline (`eval_report.json`, `lora_report.json`)
| Metric | Measured Value | Notes / Source |
|---|---|---|
| Rule router benchmark accuracy | 30 / 30 (100.0%) | In-repo `docs/data_card.md` benchmark (`docs`: 10/10, `sql`: 10/10, `both`: 10/10). *Reflects benchmark rule coverage, not out-of-distribution accuracy.* (`results/eval_report.json`) |
| SQL guardrail block rate (adversarial) | 10 / 10 (100.0%) | Blocked `DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `TRUNCATE`, multi-statement, `pg_sleep`, `SELECT INTO`, `COPY` (`results/eval_report.json`) |
| Valid SQL pass rate | 5 / 5 (100.0%) | Verified `LIMIT` enforcement & markdown fence stripping (`results/eval_report.json`) |
| Ragas LLM-as-a-judge eval | `skipped` | Requires `GEMINI_API_KEY` and `pip install -e ".[eval]"` (`results/eval_report.json`) |
| LoRA router pipeline (`Qwen/Qwen2.5-0.5B-Instruct`) | `dry_run_validated` | 24 train / 6 val stratified JSONL splits (`docs`/`sql`/`both` balanced); re-run with `--train` on GPU (`results/lora_report.json`) |

---

## Testing, Linting & Evaluations
```bash
# Lint, format check & strict type check
ruff check src tests scripts
ruff format --check src tests scripts
mypy src

# Unit tests (no Docker required)
pytest -m "not integration"

# Full test suite (requires Postgres & Qdrant populated via run_etl.py / run_ingest.py)
pytest

# Re-run deterministic evaluation suite -> results/eval_report.json
python scripts/run_eval.py

# Prepare LoRA router splits & validate config -> results/lora_report.json
python scripts/train_router_lora.py
# To fit adapter weights (GPU recommended):
# pip install -e ".[ml]" && python scripts/train_router_lora.py --train
```

---

## Key Interview Talking Points
- **Why hybrid RAG (`bge-small` + `BM25/IDF` + RRF)?** Dense vectors capture semantic paraphrases (e.g., "supply chain concentration"), while BM25 captures exact financial terms, tickers, and Item numbers; Reciprocal Rank Fusion combines ranks without score calibration.
- **Defense-in-depth for Text-to-SQL:** Prompt constraints + `sqlparse` single-statement read-only validation + mandatory `LIMIT` + PostgreSQL `copilot_ro` role with `default_transaction_read_only=on` and `statement_timeout=10s`.
- **LangGraph parallel fan-out & reducers:** Hybrid queries run `rag_agent` and `sql_agent` concurrently; `trace` uses `Annotated[list[dict[str, Any]], operator.add]` so concurrent branch updates merge safely.
- **Graceful degradation & observability:** `LLM_PROVIDER=auto` runs Gemini when keyed and deterministic fallback when keyless, with optional LangSmith tracing and real measured metrics in `results/*.json`.
- **Production readiness:** Non-root multi-stage Dockerfile, Docker Compose healthchecks, Kubernetes manifests with liveness/readiness probes and HPA, GitHub Actions CI, and a cost-conscious AWS deployment runbook.
