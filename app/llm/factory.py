"""LLM factory — Ollama / OpenAI / Mock / Qwen via Ollama."""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.llm.base import BaseLLM
from app.llm.providers import MockLLM, OllamaLLM, OpenAILLM


class LLMFactory:
    @staticmethod
    def create(settings: Settings | None = None) -> BaseLLM:
        settings = settings or get_settings()
        provider = settings.llm_provider.lower().strip()
        if provider in {"mock", "test"}:
            return MockLLM(model=settings.llm_model)
        if provider in {"ollama", "qwen", "llama", "llama3"}:
            return OllamaLLM(
                model=settings.llm_model,
                base_url=settings.ollama_base_url,
            )
        if provider == "openai":
            return OpenAILLM(
                model=settings.openai_model or settings.llm_model,
                api_key=settings.openai_api_key,
            )
        # Default: try Ollama, mock on failure inside provider
        return OllamaLLM(model=settings.llm_model, base_url=settings.ollama_base_url)
