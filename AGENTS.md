# AGENTS.md — Project Rules

## Goal
Build a **Multi-Agent Research and Analytics Copilot** as a portfolio project.
A user asks a question; a LangGraph agent decides whether to search documents (RAG over Qdrant), query a database (text-to-SQL over PostgreSQL), or both; a critic checks the draft; a writer returns a cited answer.

## Domain
Public-company financial analysis (SEC EDGAR 10-K HTML filings + SEC XBRL `companyfacts` financials + `yfinance` company metadata & stock prices).

## Stack
Python 3.11+, LangGraph, LangChain, Qdrant, FastAPI, PostgreSQL, PySpark, PyTorch, Hugging Face (LoRA/PEFT), Ragas, LangSmith, Docker, Kubernetes, GitHub Actions, AWS.

## Working Rules
1. Work one phase at a time. Before coding each phase, write a short plan (files to create, steps) and wait for approval.
2. Keep the repo clean: `src/` layout, `pyproject.toml`, `.env.example` (never commit secrets), `README.md` updated every phase.
3. Write tests (`pytest`) for every module. Run them and show the output.
4. Never invent metrics. Every number in `README.md` must come from a script in the repo that can be re-run. Save results to `results/*.json`.
5. Use type hints, docstrings, and small functions. Prefer simple, readable code over clever code.
6. Use free or low-cost options wherever possible (local Docker for Postgres and Qdrant, Gemini free tier or a local model for LLM calls).
7. At the end of each phase, provide: what was built, how to run it, what to understand for interviews, and the exact git commit message.
