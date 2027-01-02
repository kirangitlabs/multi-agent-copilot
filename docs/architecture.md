# Architecture & LangGraph Design

## System Overview

```mermaid
flowchart LR
    U["User / Browser UI / CLI"] --> API["FastAPI Service (src/copilot/api)"]
    API --> G["LangGraph StateGraph"]

    subgraph Agents["Multi-Agent Workflow"]
        R["router"]
        RAG["rag_agent"]
        SQL["sql_agent"]
        DW["draft_writer"]
        C["critic"]
        FW["final_writer"]

        R -->|docs| RAG
        R -->|sql| SQL
        R -->|both (parallel fan-out)| RAG
        R -->|both (parallel fan-out)| SQL
        RAG --> DW
        SQL --> DW
        DW --> C
        C -->|"revise (< max_revisions)"| DW
        C -->|approved| FW
    end

    RAG --> QD[("Qdrant (sec_10k_chunks)\nDense bge-small + Sparse BM25/IDF")]
    SQL --> PG[("PostgreSQL 16 (copilot_ro)\ncompanies, financials, stock_prices")]
    G --> LS["LangSmith Tracing (optional)"]
    FW --> API
```

## Key Design Decisions

1. **Dual-store retrieval**
   - Qualitative disclosures (`Item 1`, `Item 1A`, `Item 7`, `Item 7A` of SEC 10-K HTML filings) are chunked and stored in **Qdrant** with hybrid dense (`BAAI/bge-small-en-v1.5`) + sparse (`Qdrant/bm25` with `Modifier.IDF`) vectors fused via RRF.
   - Structured annual financials (SEC XBRL `companyfacts`), company metadata, and daily OHLCV prices are cleaned via **PySpark** and stored in **PostgreSQL 16**.

2. **Defense-in-depth for Text-to-SQL**
   - Layer 1: Prompt instructs single read-only `SELECT`/`WITH` query over allowed tables.
   - Layer 2: `validate_read_only_sql()` strips comments/literals, parses statements via `sqlparse`, blocks DDL/DML/dangerous PostgreSQL functions (`pg_sleep`, `COPY`, `DROP`, etc.), rejects multi-statement payloads, and appends a `LIMIT`.
   - Layer 3: Executes strictly as PostgreSQL role `copilot_ro` (`SELECT`-only, `default_transaction_read_only=on`, `statement_timeout=10s`, `conn.read_only=True`).

3. **Parallel fan-out with reducer state**
   - For `both` queries, LangGraph routes simultaneously to `rag_agent` and `sql_agent`.
   - `CopilotState.trace` uses `Annotated[list[dict[str, Any]], operator.add]` so concurrent branches merge execution traces safely without overwriting each other.

4. **Deterministic fallback + Gemini free tier**
   - Setting `LLM_PROVIDER=auto` uses Google Gemini (`gemini-2.5-flash`) whenever `GEMINI_API_KEY` is provided and switches transparently to deterministic rule-based routing, SQL templates, excerpt synthesis, and citation checking when offline or keyless.

5. **Critic verification loop**
   - Checks that quantitative claims include `[PostgreSQL]` citations, qualitative claims include `[TICKER FYXXXX Item X]` citations, and drafts are non-empty.
   - Optional LLM critic additionally validates numeric grounding against SQL rows and 10-K excerpts.
   - Loops back to `draft_writer` up to `MAX_CRITIC_REVISIONS` times.

6. **LoRA/PEFT Router Fine-Tuning**
   - `src/copilot/ml/` prepares stratified `docs` / `sql` / `both` instruction-tuning JSONL splits from the benchmark questions and configures a compact `Qwen/Qwen2.5-0.5B-Instruct` LoRA adapter (`r=8`, `alpha=16`).
   - Run with `--dry-run` (default) on CPU to validate data/config, or `--train` on GPU to fit adapter weights.
