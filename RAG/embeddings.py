import json
import math
from typing import Iterable
from urllib import error, request

from .config import CONFIG


class OllamaEmbeddingClient:
    def __init__(
        self,
        model: str = CONFIG.ollama_embed_model,
        base_url: str = CONFIG.ollama_base_url,
        batch_size: int = CONFIG.ollama_embed_batch_size,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch: list[str] = []

        for text in texts:
            batch.append(text)
            if len(batch) >= self.batch_size:
                embeddings.extend(self._embed_batch(batch))
                batch = []

        if batch:
            embeddings.extend(self._embed_batch(batch))

        return normalize_embeddings(embeddings)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps(
            {
                "model": self.model,
                "input": texts,
            }
        ).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=CONFIG.ollama_timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except error.URLError as exc:
            raise RuntimeError(
                "Could not connect to Ollama. Start Ollama and run "
                f"`ollama pull {self.model}` before building the index."
            ) from exc

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(f"Unexpected Ollama embedding response: {payload}")

        return embeddings


def normalize_embeddings(matrix: list[list[float]]) -> list[list[float]]:
    normalized: list[list[float]] = []
    for vector in matrix:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            normalized.append(vector)
        else:
            normalized.append([value / norm for value in vector])

    return normalized
