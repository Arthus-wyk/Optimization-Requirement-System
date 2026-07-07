from pathlib import Path

from RAG.loader import load_documents

PROJECT_ROOT = Path(__file__).resolve().parents[1]

path=PROJECT_ROOT / "raw"

load_documents(path)