"""LLM provider factory.

Default provider is local Ollama. API models can be enabled through environment
variables without changing the graph code.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence
from urllib import error, request

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from openai import OpenAI


_DOTENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def _load_dotenv(path: Path = _DOTENV_PATH) -> None:
    """Load .env values once without overriding existing process env vars."""
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv()


def _prefixed_env(env_prefix: str | None, key: str) -> str | None:
    if env_prefix:
        value = os.getenv(f"{env_prefix}_{key}")
        if value:
            return value
    return None


def _first_env(*keys: str) -> str | None:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return None


def _resolve_provider(provider: str | None, env_prefix: str | None) -> str:
    selected_provider = (
        provider
        or _prefixed_env(env_prefix, "PROVIDER")
        or _first_env("LLM_PROVIDER", "MODEL_PROVIDER")
        or "ollama"
    )
    return selected_provider.strip().lower().replace("-", "_").replace(" ", "_")


def _env_flag(*keys: str) -> bool | None:
    value = _first_env(*keys)
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


class ChatModel(Protocol):
    model: str

    def invoke(self, messages: Sequence[BaseMessage | dict[str, Any]]) -> AIMessage:
        ...

    def with_structured_output(self, *args: Any, **kwargs: Any) -> "ChatModel":
        ...


def _message_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(item) for item in value)
    return str(value)


def _to_openai_message(message: BaseMessage | dict[str, Any]) -> dict[str, Any]:
    if isinstance(message, dict):
        payload = {
            "role": str(message.get("role", "user")),
            "content": _message_content(message.get("content", "")),
        }
        if "reasoning_details" in message:
            payload["reasoning_details"] = message["reasoning_details"]
        return payload

    if isinstance(message, SystemMessage):
        return {"role": "system", "content": _message_content(message.content)}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": _message_content(message.content)}
    if isinstance(message, AIMessage):
        payload = {"role": "assistant", "content": _message_content(message.content)}
        reasoning_details = message.additional_kwargs.get("reasoning_details")
        if reasoning_details is not None:
            payload["reasoning_details"] = reasoning_details
        return payload

    role = getattr(message, "type", "user")
    if role == "human":
        role = "user"
    elif role == "ai":
        role = "assistant"
    return {"role": role, "content": _message_content(getattr(message, "content", ""))}


@dataclass
class OpenAIChatModel:
    client: OpenAI
    model: str
    temperature: float = 0.0
    extra_body: dict[str, Any] | None = None

    @property
    def model_name(self) -> str:
        return self.model

    def invoke(self, messages: Sequence[BaseMessage | dict[str, Any]]) -> AIMessage:
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_openai_message(message) for message in messages],
            "temperature": self.temperature,
        }
        if self.extra_body:
            create_kwargs["extra_body"] = self.extra_body

        response = self.client.chat.completions.create(**create_kwargs)
        assistant_message = response.choices[0].message
        additional_kwargs: dict[str, Any] = {}
        reasoning_details = getattr(assistant_message, "reasoning_details", None)
        if reasoning_details is not None:
            additional_kwargs["reasoning_details"] = reasoning_details

        return AIMessage(
            content=_message_content(getattr(assistant_message, "content", "")),
            additional_kwargs=additional_kwargs,
        )

    def with_structured_output(self, *args: Any, **kwargs: Any) -> "ChatModel":
        raise NotImplementedError(
            "Structured output is not implemented for OpenAIChatModel; "
            "the graph will fall back to prompt-based JSON extraction."
        )


@dataclass
class OllamaCloudChatModel:
    model: str
    api_key: str
    base_url: str = "https://ollama.com"
    temperature: float = 0.0
    timeout_seconds: float = 300.0

    @property
    def model_name(self) -> str:
        return self.model

    def invoke(self, messages: Sequence[BaseMessage | dict[str, Any]]) -> AIMessage:
        payload = {
            "model": self.model,
            "messages": [_to_openai_message(message) for message in messages],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url.rstrip('/')}/api/chat"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        req = request.Request(url, data=body, headers=headers, method="POST")

        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama Cloud request failed with HTTP {exc.code}: {details}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(f"Ollama Cloud request failed: {exc}") from exc

        content = response_payload.get("message", {}).get("content")
        if content is None:
            content = response_payload.get("response", "")

        return AIMessage(content=_message_content(content))

    def with_structured_output(self, *args: Any, **kwargs: Any) -> "ChatModel":
        raise NotImplementedError(
            "Structured output is not implemented for OllamaCloudChatModel; "
            "the graph will fall back to prompt-based JSON extraction."
        )


def get_chat_model(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    env_prefix: str | None = None,
) -> ChatModel:
    selected_provider = _resolve_provider(provider, env_prefix)

    if selected_provider == "ollama":
        from langchain_ollama import ChatOllama

        selected_model = model or _prefixed_env(env_prefix, "MODEL") or _first_env(
            "OLLAMA_MODEL",
            "MODEL",
        )
        selected_base_url = base_url or _prefixed_env(env_prefix, "BASE_URL") or _first_env(
            "OLLAMA_BASE_URL",
            "BASE_URL",
        )
        if not selected_model:
            raise ValueError(
                "No Ollama model configured. Set OLLAMA_MODEL in .env or the environment, "
                "or pass model= explicitly."
            )

        return ChatOllama(
            model=selected_model,
            base_url=selected_base_url or "http://localhost:11434",
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        )

    if selected_provider == "ollama_cloud":
        selected_model = model or _prefixed_env(env_prefix, "MODEL") or _first_env(
            "OLLAMA_CLOUD_MODEL",
            "OLLAMA_MODEL",
            "MODEL",
        ) or "gpt-oss:120b-cloud"
        selected_base_url = base_url or _prefixed_env(env_prefix, "BASE_URL") or _first_env(
            "OLLAMA_CLOUD_BASE_URL",
            "OLLAMA_CLOUD_HOST",
        ) or "https://ollama.com"
        selected_api_key = api_key or _prefixed_env(env_prefix, "API_KEY") or _first_env(
            "OLLAMA_CLOUD_API_KEY",
            "OLLAMA_API_KEY",
        )
        if not selected_api_key:
            raise ValueError(
                "No Ollama Cloud API key configured. Set OLLAMA_CLOUD_API_KEY "
                "or OLLAMA_API_KEY, or pass api_key= explicitly."
            )

        return OllamaCloudChatModel(
            model=selected_model,
            api_key=selected_api_key,
            base_url=selected_base_url,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            timeout_seconds=float(os.getenv("OLLAMA_CLOUD_TIMEOUT_SECONDS", "300")),
        )

    if selected_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        selected_model = model or _prefixed_env(env_prefix, "MODEL") or _first_env(
            "GEMINI_MODEL",
            "MODEL",
        )
        selected_api_key = api_key or _prefixed_env(env_prefix, "API_KEY") or _first_env(
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "API_KEY",
        )
        if not selected_model:
            raise ValueError(
                "No Gemini model configured. Set GEMINI_MODEL in .env or the environment, "
                "or pass model= explicitly."
            )
        if not selected_api_key:
            raise ValueError(
                "No Gemini API key configured. Set GEMINI_API_KEY or GOOGLE_API_KEY, "
                "or pass api_key= explicitly."
            )

        return ChatGoogleGenerativeAI(
            model=selected_model,
            google_api_key=selected_api_key,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        )

    if selected_provider not in {"openai", "openrouter"}:
        raise ValueError(
            f"Unsupported provider: {selected_provider}. "
            "Supported providers are ollama, ollama_cloud, openai, openrouter, and gemini."
        )

    selected_model = model or _prefixed_env(env_prefix, "MODEL") or _first_env(
        "OPENAI_MODEL",
        "OPENROUTER_MODEL",
        "API_MODEL",
        "MODEL",
    )
    selected_base_url = base_url or _prefixed_env(env_prefix, "BASE_URL") or _first_env(
        "OPENAI_BASE_URL",
        "OPENROUTER_BASE_URL",
        "API_BASE_URL",
        "BASE_URL",
    )
    selected_api_key = api_key or _prefixed_env(env_prefix, "API_KEY") or _first_env(
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "API_KEY",
    )
    if not selected_model:
        raise ValueError(
            "No chat model configured. Set OPENAI_MODEL in .env or the environment, "
            "or pass model= explicitly."
        )

    client_kwargs: dict[str, object] = {}
    if selected_base_url:
        client_kwargs["base_url"] = selected_base_url
    if selected_api_key:
        client_kwargs["api_key"] = selected_api_key

    extra_body: dict[str, Any] | None = None
    reasoning_keys = ["OPENAI_REASONING_ENABLED", "API_REASONING_ENABLED", "REASONING_ENABLED"]
    if env_prefix:
        reasoning_keys.insert(0, f"{env_prefix}_REASONING_ENABLED")
    reasoning_enabled = _env_flag(*reasoning_keys)
    if reasoning_enabled:
        extra_body = {"reasoning": {"enabled": True}}

    return OpenAIChatModel(
        client=OpenAI(**client_kwargs),
        model=selected_model,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        extra_body=extra_body,
    )
