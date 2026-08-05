"""Concrete LLM providers with graceful fallbacks."""

from __future__ import annotations

import json
from typing import Any

import httpx

from app.core.logging import get_logger
from app.llm.base import BaseLLM

logger = get_logger(__name__)


class MockLLM(BaseLLM):
    """Deterministic offline LLM for tests and demos."""

    async def complete(self, prompt: str, system: str | None = None) -> str:
        lower = prompt.lower()
        if "bedroom" in lower:
            plan = (
                "Plan: Add a bedroom adjacent to the hallway. "
                "Reduce living room width by 15% and insert a new room node. "
                "Ensure natural lighting via an exterior window."
            )
        elif "lighting" in lower or "natural light" in lower:
            plan = (
                "Plan: Increase window count on south-facing walls, "
                "avoid deep rooms without daylight, and prefer open sightlines to openings."
            )
        elif "optimize" in lower:
            plan = (
                "Plan: Compact circulation, cluster wet rooms, "
                "maximize living/dining adjacency, and validate non-overlapping polygons."
            )
        else:
            plan = (
                "Plan: Analyze current scene graph, propose spatial improvements, "
                "and validate geometry before export."
            )
        return (
            f"{plan}\n"
            "Optimizations:\n"
            "- Improve room adjacency for functional zoning\n"
            "- Preserve egress paths through door connections\n"
            "- Validate overlaps with the geometry engine\n"
            f"Model: {self.model}"
        )


class OllamaLLM(BaseLLM):
    """Ollama HTTP API client (Qwen / Llama3 / etc.)."""

    def __init__(self, model: str, base_url: str, temperature: float = 0.2) -> None:
        super().__init__(model, temperature)
        self.base_url = base_url.rstrip("/")

    async def complete(self, prompt: str, system: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt if system is None else f"{system}\n\n{prompt}",
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return str(data.get("response", ""))
        except Exception as exc:  # noqa: BLE001
            logger.warning("ollama_unavailable_fallback_mock", error=str(exc))
            return await MockLLM(self.model, self.temperature).complete(prompt, system)


class OpenAILLM(BaseLLM):
    """OpenAI Chat Completions (optional)."""

    def __init__(self, model: str, api_key: str, temperature: float = 0.2) -> None:
        super().__init__(model, temperature)
        self.api_key = api_key

    async def complete(self, prompt: str, system: str | None = None) -> str:
        if not self.api_key:
            logger.warning("openai_api_key_missing_fallback_mock")
            return await MockLLM(self.model, self.temperature).complete(prompt, system)
        try:
            from openai import AsyncOpenAI  # type: ignore

            client = AsyncOpenAI(api_key=self.api_key)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("openai_unavailable_fallback_mock", error=str(exc))
            return await MockLLM(self.model, self.temperature).complete(prompt, system)


def parse_optimizations(text: str) -> list[str]:
    lines = [ln.strip("-• ").strip() for ln in text.splitlines()]
    opts = [
        ln
        for ln in lines
        if ln
        and (
            ln[0].isdigit()
            or "optim" in ln.lower()
            or ln.startswith("Improve")
            or ln.startswith("Preserve")
            or ln.startswith("Validate")
            or ln.startswith("Increase")
            or ln.startswith("Compact")
            or ln.startswith("Reduce")
        )
    ]
    if not opts:
        opts = [ln for ln in lines if ln.startswith("-") or "room" in ln.lower()]
    return opts[:8] or ["No structured optimizations parsed; see full plan text."]


def try_parse_json_block(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None
