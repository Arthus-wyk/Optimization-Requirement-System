import pickle
from typing import Any

from .config import CONFIG
from .embeddings import OllamaEmbeddingClient
from .indexer import INDEX_FILE, BM25_INDEX_FILE, tokenize
from .splitter import Chunk


class Retriever:
    def __init__(self) -> None:
        if not INDEX_FILE.exists():
            raise RuntimeError(
                f"Index not found at {INDEX_FILE}. Run: python -m src.rag_system.indexer"
            )

        with INDEX_FILE.open("rb") as file:
            payload = pickle.load(file)
        if CONFIG.BM25_ENABLE:
            with BM25_INDEX_FILE.open("rb") as f:
                bm25_payload = pickle.load(f)
                self.bm25 = bm25_payload["bm25"]
                self.bm25_ids = bm25_payload["ids"]
                self.bm25_documents = bm25_payload["documents"]
                self.bm25_metadatas = bm25_payload["metadatas"]

        self.matrix = payload.get("embeddings", payload.get("matrix"))
        self.metadatas: list[dict[str, Any]] = payload.get(
            "metadatas",
            [{} for _ in payload["documents"]],
        )
        self.chunks = self._build_chunks(payload["documents"], self.metadatas)
        self.embedder = OllamaEmbeddingClient(model=payload["embedding_model"])

    def _build_chunks(
        self,
        documents: list[Any],
        metadatas: list[dict[str, Any]],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for index, document in enumerate(documents):
            if isinstance(document, Chunk):
                chunks.append(document)
                continue

            metadata = metadatas[index] if index < len(metadatas) else {}
            chunks.append(Chunk(text=str(document), metadata=metadata))
        return chunks

    def _metadata_type(self, index: int) -> str:
        metadata = self.chunks[index].metadata
        return str(metadata.get("type") or metadata.get("source_type") or "")

    def _candidate_indices(self, document_type: str | None) -> list[int]:
        if document_type is None:
            return list(range(len(self.chunks)))

        expected_type = document_type.strip().casefold()
        return [
            index
            for index in range(len(self.chunks))
            if self._metadata_type(index).strip().casefold() == expected_type
        ]

    def vector_search(
        self,
        query: str,
        candidate_k: int,
        candidate_indices: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed_query(query)
        indices = candidate_indices or list(range(len(self.matrix)))
        scores = {
            index: sum(
                chunk_value * query_value
                for chunk_value, query_value in zip(self.matrix[index], query_vector)
            )
            for index in indices
        }
        top_indices = sorted(indices, key=scores.__getitem__, reverse=True)[:candidate_k]
        return [(index, float(scores[index])) for index in top_indices]

    def bm25_search(
        self,
        query: str,
        candidate_k: int,
        candidate_indices: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        indices = candidate_indices or list(range(len(scores)))
        top_indices = sorted(indices, key=scores.__getitem__, reverse=True)[:candidate_k]
        return [(index, float(scores[index])) for index in top_indices]

    def search(
        self,
        query: str,
        top_k: int | None = None,
        document_type: str | None = "CWE",
    ) -> list[tuple[Chunk, float]]:
        k = top_k or CONFIG.top_k
        candidate_k = max(k * 4, 20)
        candidate_indices = self._candidate_indices(document_type)
        if not candidate_indices:
            return []

        vector_weight = 1.0
        bm25_weight = 0.2
        rrf_k = 60

        vector_results = self.vector_search(query, candidate_k, candidate_indices)
        vector_scores = {index: score for index, score in vector_results}

        fused_scores: dict[int, float] = {}

        for rank, (index, _score) in enumerate(vector_results, start=1):
            fused_scores[index] = (
                    fused_scores.get(index, 0.0)
                    + vector_weight / (rrf_k + rank)
            )

        if CONFIG.BM25_ENABLE:
            bm25_results = self.bm25_search(query, candidate_k, candidate_indices)

            for rank, (index, _score) in enumerate(bm25_results, start=1):
                fused_scores[index] = (
                        fused_scores.get(index, 0.0)
                        + bm25_weight / (rrf_k + rank)
                )

        top_indices = sorted(
            fused_scores.keys(),
            key=lambda index: fused_scores[index],
            reverse=True,
        )[:k]

        results: list[tuple[Chunk, float]] = []
        for rank, index in enumerate(top_indices, start=1):
            chunk = self.chunks[index]
            metadata = dict(chunk.metadata)
            metadata["rag_rank"] = rank
            metadata["rag_fused_score"] = float(fused_scores[index])
            metadata["rag_vector_score"] = float(vector_scores.get(index, 0.0))
            results.append((Chunk(text=chunk.text, metadata=metadata), float(fused_scores[index])))

        return results
