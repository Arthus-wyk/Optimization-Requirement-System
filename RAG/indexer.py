import pickle

from .config import CONFIG
from .embeddings import OllamaEmbeddingClient
from .loader import load_documents
from .splitter import split_documents
from .vector_store import save_chroma_index
from rank_bm25 import BM25Okapi

INDEX_FILE = CONFIG.index_dir / "ollama_embeddings_index.pkl"
BM25_INDEX_FILE = CONFIG.index_dir / "bm25_index.pkl"


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def build_index() -> None:
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.raw_data_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(CONFIG.raw_data_dir)
    if not documents:
        raise RuntimeError(f"No .txt or .md documents found in {CONFIG.raw_data_dir}")

    chunk_texts = [
        "\n".join(
            part
            for part in [
                f"ID: {document.id}",
                f"Type: {document.type}",
                f"Title: {document.title}",
                f"Path: {document.source}",
                f"Text: {document.text}",
            ]
            if part.strip()
        )
        for document in documents
    ]

    embedder = OllamaEmbeddingClient()
    embeddings = embedder.embed_texts(chunk_texts)


    ids = [document.id for document in documents]
    metadatas = [{
        "type": document.type,
        "id": document.id,
        "title": document.title
    }
        for document in documents
    ]
    payload = {
        "embedding_provider": "ollama",
        "embedding_model": CONFIG.ollama_embed_model,
        "embedding_base_url": CONFIG.ollama_base_url,
        "ids": ids,
        "documents": chunk_texts,
        "embeddings": embeddings,
        "metadatas": metadatas,
    }

    with INDEX_FILE.open("wb") as file:
        pickle.dump(payload, file)



    if CONFIG.chroma_enabled:
        save_chroma_index(
            ids=ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    if CONFIG.BM25_ENABLE:
        tokenized_docs = [tokenize(text) for text in chunk_texts]
        bm25 = BM25Okapi(tokenized_docs)
        bm25_payload = {
            "ids": ids,
            "documents": chunk_texts,
            "metadatas": metadatas,
            "bm25": bm25,
            "tokenizer": "lower_split",
        }
        with BM25_INDEX_FILE.open("wb") as f:
            pickle.dump(bm25_payload, f)

    print(f"Indexed {len(documents)} chunks from {len(documents)} documents.")
    print(f"Embedding model: {CONFIG.ollama_embed_model}")
    print(f"Saved index to {INDEX_FILE}")
    if CONFIG.chroma_enabled:
        print(f"Saved Chroma collection to {CONFIG.chroma_path}")


if __name__ == "__main__":
    build_index()
