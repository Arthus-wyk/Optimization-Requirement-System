"""LLM provider factory.

Default provider is local Ollama. API models can be enabled through environment
variables without changing the graph code.
"""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel


Provider = Literal["ollama", "openai"]


def get_chat_model(provider: str | None = None) -> BaseChatModel:
    """Create a chat model from environment configuration.

    Environment variables:
    - LLM_PROVIDER: "ollama" or "openai". Defaults to "ollama".
    - OLLAMA_MODEL: Ollama model name. Defaults to "qwen2.5:7b".
    - OLLAMA_BASE_URL: Ollama endpoint. Defaults to "http://localhost:11434".
    - OPENAI_MODEL: API model name. Defaults to "gpt-4.1-mini".
    - OPENAI_API_KEY: API key for OpenAI or compatible endpoint.
    - OPENAI_BASE_URL: Optional OpenAI-compatible API base URL.
    """
    selected = (provider or os.getenv("LLM_PROVIDER") or "ollama").strip().lower()

    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            format="json",
        )

    if selected == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, object] = {
            "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
        }
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    raise ValueError(f"Unsupported LLM_PROVIDER: {selected!r}. Use 'ollama' or 'openai'.")
