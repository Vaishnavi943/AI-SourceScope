"""Central configuration. All tunables (thresholds, model names, limits) live here."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]  # .../backend


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # LLM
    llm_provider: str = "claude"
    llm_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    llm_max_tokens: int = 800

    # Embeddings
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    openai_embedding_model: str = "text-embedding-3-small"

    # Retrieval
    top_k: int = 5
    abstain_threshold: float = 0.35

    # Agentic limits (Phase 9+)
    max_rewrites: int = 2
    max_regenerations: int = 1
    # With 500-char chunks ONE relevant passage is often enough, so the default is 1 (not 2).
    # Raise to 2 only if the agent evaluation (Phase 12) shows it reduces wrong answers.
    min_relevant_chunks: int = 1
    max_subqueries: int = 3                 # multi-part questions are split into at most this many searches
    max_grade_chunks: int = 12              # passages sent to the relevance grader (best scores first)
    max_context_chunks: int = 8             # relevant passages passed to the answer prompt
    history_window: int = 6                 # last N chat messages used by the router and follow-up rewriting
    graph_recursion_limit: int = 40         # hard stop for the LangGraph run (loops are also capped above)

    # Retrieval upgrades (Phase 8). Defaults keep the plain vector search; evaluate before switching.
    retrieval_mode: str = "vector"          # vector | hybrid (BM25 + vector, Reciprocal Rank Fusion)
    rerank: bool = False                    # cross-encoder rerank of the candidate pool
    candidate_pool: int = 20                # candidates per ranker, and how many the reranker scores
    rrf_k: int = 60                         # RRF constant: score = sum 1/(rrf_k + rank)
    reranker_model: str = "BAAI/bge-reranker-base"

    # Agent memory + clarification (Phase 10)
    checkpointer: str = "sqlite"            # sqlite | postgres | memory  (memory forgets everything on restart)
    checkpoint_db: Path = BASE_DIR / "data" / "checkpoints.sqlite"
    database_url: str = ""                  # postgresql://user:pass@host:5432/db   (CHECKPOINTER=postgres)
    clarify_enabled: bool = True            # ask a clarifying question for ambiguous messages (interactive runs only)

    # LangSmith tracing (optional). Prompts and passages are sent to LangSmith when enabled.
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "sourcescope"

    # API
    # Comma-separated list of allowed browser origins, e.g. "https://sourcescope.vercel.app,http://localhost:5173".
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origin_regex: str = ""             # optional, e.g. r"https://sourcescope-.*\.vercel\.app" for Vercel preview deployments

    # Abuse / cost protection for a public deployment (0 = off). One "unit" = one simple question; an agentic question
    # costs 4 units and a clarification resume 3, because the agent makes several LLM calls.
    rate_limit_per_hour: int = 0            # units per client IP per hour
    daily_request_cap: int = 0              # units per day across ALL clients (a hard stop for your API bill)

    # Ingestion
    request_delay_seconds: float = 1.0

    # Paths
    sources_file: Path = BASE_DIR / "app" / "ingest" / "sources.yaml"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    chunks_dir: Path = BASE_DIR / "data" / "chunks"
    eval_results_dir: Path = BASE_DIR / "eval" / "results"
    sqlite_url: str = f"sqlite:///{BASE_DIR / 'data' / 'sourcescope.db'}"

    @property
    def embedding_id(self) -> str:
        """Identifies the embedding model; stored on each Chroma collection."""
        name = self.openai_embedding_model if self.embedding_provider == "openai" else self.embedding_model
        return f"{self.embedding_provider}:{name}"


settings = Settings()
