"""Abstract LLM client."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseLLM(ABC):
    """Replaceable LLM interface (Ollama / OpenAI / Qwen / Mock)."""

    def __init__(self, model: str, temperature: float = 0.2) -> None:
        self.model = model
        self.temperature = temperature

    @abstractmethod
    async def complete(self, prompt: str, system: str | None = None) -> str:
        """Return a completion string."""

    async def complete_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        text = await self.complete(prompt, system=system)
        return {"raw": text}
