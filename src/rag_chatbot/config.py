"""Settings, from environment variables (or a .env file next to where the service runs). Read once at startup."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- API
    api_key: str = Field("", description="Bearer token every /v1 call must carry. Required.")
    host: str = "0.0.0.0"
    port: int = 8000

    # ---- who the chatbot is about (used in its prompt and fixed replies)
    subject_name: str = "Martin Murtiono"
    subject_first_name: str = "Martin"
    subject_pronouns: str = Field(
        "he/him/his", description="subject/object/possessive, e.g. she/her/her, they/them/their"
    )

    # ---- documents and index
    knowledge_dir: Path = Path("knowledge")
    db_path: Path = Path("data/rag.db")
    reindex_interval_seconds: float = Field(
        5.0, description="How often the knowledge folder is checked for changes (0 = never)"
    )
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 180

    # ---- the embedding model: BAAI/bge-small-en-v1.5, served by llama.cpp (llama-server --embedding) on the GPU
    embed_url: str = "http://localhost:8082"
    embed_model: str = Field(
        "BAAI/bge-small-en-v1.5", description="Its name, kept with the index: changing it re-embeds every document"
    )
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embed_passage_prefix: str = ""
    embed_timeout_seconds: float = 30

    # ---- the reranker: BAAI/bge-reranker-v2-m3, served by llama.cpp (llama-server --reranking) on the GPU
    rerank_url: str = "http://localhost:8083"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_seconds: float = 30

    # ---- retrieval
    candidates: int = Field(20, description="Candidates from each of the two searches (dense, keyword)")
    top_k: int = Field(4, description="Passages given to the LLM at most")
    relevance_threshold: float = Field(
        0.03,
        description="Reranker relevance (0–1) a passage needs to the question; none above it = not answerable",
    )

    # ---- generation: any OpenAI-compatible chat completions server (llama.cpp, vLLM, …)
    llm_url: str = "http://localhost:8081"
    llm_model: str = Field("", description="Sent as `model`; llama.cpp ignores it, vLLM needs it")
    llm_api_key: str = ""
    llm_max_tokens: int = 350
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 60
    max_queue: int = Field(8, description="Questions that may wait for the LLM; more are turned away (busy)")

    @property
    def pronouns(self) -> tuple[str, str, str]:
        parts = [p.strip() for p in self.subject_pronouns.split("/")]
        while len(parts) < 3:
            parts.append(parts[-1])
        return parts[0], parts[1], parts[2]
