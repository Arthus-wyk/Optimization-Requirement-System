from dataclasses import dataclass
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


if load_dotenv:
    load_dotenv()


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default

    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RagConfig:
    raw_data_dir: Path = PROJECT_ROOT / "raw"
    index_dir: Path = PROJECT_ROOT / "index"
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "bge-large")
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "deepseek-r1:8b")
    ollama_embed_batch_size: int = int(os.getenv("OLLAMA_EMBED_BATCH_SIZE", "16"))
    ollama_timeout_seconds: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
    rag_cwe_score_threshold: float = float(os.getenv("RAG_CWE_SCORE_THRESHOLD", "0.016"))
    rag_cwe_vector_score_threshold: float = float(
        os.getenv("RAG_CWE_VECTOR_SCORE_THRESHOLD", "0")
    )
    rag_cwe_min_relative_score: float = float(os.getenv("RAG_CWE_MIN_RELATIVE_SCORE", "0.98"))
    rag_cwe_max_matches: int = int(os.getenv("RAG_CWE_MAX_MATCHES", "2"))
    chroma_enabled: bool = env_bool("CHROMA_ENABLED", False)
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", str(PROJECT_ROOT / "vector_db")))
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "enterprise_rag")
    BM25_ENABLE:bool=False


CONFIG = RagConfig()
