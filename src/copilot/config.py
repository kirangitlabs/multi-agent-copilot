"""Application configuration and domain constants."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_TICKERS: list[str] = [
    "JPM",  # Financials
    "BAC",  # Financials
    "GS",  # Financials
    "AAPL",  # Technology
    "MSFT",  # Technology
    "AMZN",  # Consumer / Retail
    "WMT",  # Consumer / Retail
    "PFE",  # Healthcare
    "JNJ",  # Healthcare
    "UNH",  # Healthcare
]


class Settings(BaseSettings):
    """Typed configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sec_user_agent: str = Field(
        default="",
        description="SEC EDGAR User-Agent header in 'Name email@domain.com' format.",
    )
    sec_rate_limit_per_sec: float = Field(
        default=5.0,
        gt=0.0,
        le=10.0,
        description="Maximum SEC EDGAR requests per second (SEC cap is 10/s).",
    )
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")
    docs_dir: Path = Path("docs")

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "copilot"
    postgres_user: str = "copilot"
    postgres_password: str = "copilot_dev_password"
    postgres_ro_user: str = "copilot_ro"
    postgres_ro_password: str = "copilot_ro_password"

    # Qdrant & Embeddings
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "sec_10k_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"

    # LLM & Observability
    llm_provider: str = Field(
        default="auto",
        description="LLM provider: 'auto', 'gemini', or 'fallback'.",
    )
    gemini_api_key: str = Field(default="", description="Google Gemini API key.")
    gemini_model: str = Field(default="gemini-2.5-flash", description="Gemini model name.")
    langchain_api_key: str = Field(default="", description="Optional LangSmith API key.")
    langchain_tracing_v2: bool = Field(default=False, description="Enable LangSmith tracing.")
    langchain_project: str = Field(
        default="multi-agent-copilot",
        description="LangSmith project name.",
    )

    # API & Agent Guardrails
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    sql_max_rows: int = Field(default=50, ge=1, le=500)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    max_critic_revisions: int = Field(default=1, ge=0, le=3)

    @field_validator("sec_user_agent")
    @classmethod
    def validate_sec_user_agent(cls, value: str) -> str:
        """Ensure SEC_USER_AGENT is provided when making SEC requests."""
        return value.strip()

    @property
    def postgres_dsn(self) -> str:
        """Return read-write PostgreSQL connection DSN."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_ro_dsn(self) -> str:
        """Return read-only PostgreSQL connection DSN."""
        return (
            f"postgresql://{self.postgres_ro_user}:{self.postgres_ro_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def require_sec_user_agent(self) -> str:
        """Return a validated SEC User-Agent or raise a clear error."""
        ua = self.sec_user_agent
        if not ua or "your.email@example.com" in ua or "YourName" in ua:
            raise ValueError(
                "SEC_USER_AGENT is not configured. Set SEC_USER_AGENT='YourName "
                "your@email.com' in .env (see .env.example)."
            )
        if "@" not in ua:
            raise ValueError(
                "SEC_USER_AGENT must include a contact email address "
                "(e.g. 'JaneDoe jane@example.com')."
            )
        return ua
