"""Multi-provider LLM and Embeddings factory for Gemini, OpenAI, and Ollama."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

ProviderName = Literal["gemini", "openai", "ollama"]

DEFAULT_MODELS: dict[str, list[str]] = {
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
    "ollama": ["llama3.2", "mistral", "qwen2.5"],
}

DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "gemini": os.getenv("DEFAULT_GEMINI_EMBEDDING", "models/text-embedding-004"),
    "openai": os.getenv("DEFAULT_OPENAI_EMBEDDING", "text-embedding-3-small"),
    "ollama": os.getenv("DEFAULT_OLLAMA_EMBEDDING", "nomic-embed-text"),
}


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for instantiating an LLM and its matching embeddings."""

    provider: ProviderName = "gemini"
    model: str | None = None
    embedding_model: str | None = None
    temperature: float = 0.2


def get_available_providers() -> list[ProviderName]:
    """Return providers ordered with configured API keys first."""
    configured: list[ProviderName] = []
    if os.getenv("GOOGLE_API_KEY"):
        configured.append("gemini")
    if os.getenv("OPENAI_API_KEY"):
        configured.append("openai")
    configured.append("ollama")

    for p in ("gemini", "openai", "ollama"):
        if p not in configured:
            configured.append(p)  # type: ignore[arg-type]
    return configured


def _is_missing_or_placeholder(value: str | None) -> bool:
    if not value:
        return True
    cleaned = value.strip()
    return not cleaned or cleaned.startswith("your-")


def validate_provider_credentials(provider: ProviderName) -> tuple[bool, str]:
    """Check whether required credentials/settings exist for the chosen provider."""
    if provider == "gemini" and _is_missing_or_placeholder(os.getenv("GOOGLE_API_KEY")):
        return False, "Missing or placeholder GOOGLE_API_KEY in your .env file."
    if provider == "openai" and _is_missing_or_placeholder(os.getenv("OPENAI_API_KEY")):
        return False, "Missing or placeholder OPENAI_API_KEY in your .env file."
    return True, "OK"


def create_chat_model(config: ProviderConfig) -> BaseChatModel:
    """Instantiate a streaming-capable LangChain chat model for the given provider."""
    ok, msg = validate_provider_credentials(config.provider)
    if not ok:
        raise ValueError(msg)

    model_name = config.model or DEFAULT_MODELS[config.provider][0]

    if config.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=config.temperature,
            streaming=True,
        )

    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            temperature=config.temperature,
            streaming=True,
        )

    if config.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name,
            temperature=config.temperature,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    raise ValueError(f"Unsupported provider: {config.provider}")


def create_embeddings(
    provider: ProviderName,
    embedding_model: str | None = None,
) -> Embeddings:
    """Instantiate LangChain embeddings for the given provider."""
    ok, msg = validate_provider_credentials(provider)
    if not ok:
        raise ValueError(msg)

    model_name = embedding_model or DEFAULT_EMBEDDING_MODELS[provider]

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model_name)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model_name)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=model_name,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    raise ValueError(f"Unsupported provider: {provider}")
