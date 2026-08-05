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
        opts: list[str] = [
            "Improve room adjacency for functional zoning",
            "Preserve egress paths through door connections",
            "Validate overlaps with the geometry engine",
        ]

        has_bedrooms = (
            "target bedrooms" in lower
            or "phòng ngủ" in lower
            or ("bedroom" in lower and any(ch.isdigit() for ch in lower))
        )
        has_lighting = any(
            key in lower
            for key in (
                "lighting",
                "natural light",
                "daylight",
                "ánh sáng",
                "improve_lighting",
            )
        )
        has_area = "m²" in prompt or "m2" in lower or "area_" in lower or "mét vuông" in lower

        if "open kitchen" in lower or "open-plan kitchen" in lower or "bếp mở" in lower:
            plan = (
                "Plan: Open the kitchen toward living/dining by removing non-structural "
                "partitions, keep a clear work triangle, and maintain a visual axis to daylight."
            )
            opts = [
                "Create open kitchen-living adjacency",
                "Preserve egress paths through door connections",
                "Validate overlaps with the geometry engine",
            ] + (
                ["Target bedroom count from requirements"] if has_bedrooms else []
            )
        elif has_bedrooms and has_lighting:
            plan = (
                "Plan: Provide the target bedroom count within the stated area, "
                "place bedrooms on daylight façades, and maximize natural lighting with "
                "exterior windows and open sightlines."
            )
            opts = [
                "Align bedroom count with structured requirements",
                "Increase daylight on exterior walls",
                "Preserve egress paths through door connections",
                "Validate overlaps with the geometry engine",
            ]
            if has_area:
                opts.insert(1, "Respect the target floor area budget")
        elif has_bedrooms:
            plan = (
                "Plan: Reach the target bedroom count by subdividing oversized living space, "
                "add hallway access to each bedroom, and ensure each bedroom has an exterior window."
            )
            opts = [
                "Align bedroom count with structured requirements",
                "Ensure each bedroom has daylight access",
                "Preserve egress paths through door connections",
                "Validate overlaps with the geometry engine",
            ]
        elif "add" in lower and ("bedroom" in lower or "phòng ngủ" in lower):
            plan = (
                "Plan: Add a bedroom adjacent to the hallway. "
                "Reduce living room width by 15% and insert a new room node. "
                "Ensure natural lighting via an exterior window."
            )
        elif has_lighting:
            plan = (
                "Plan: Increase window count on south-facing walls, "
                "avoid deep rooms without daylight, and prefer open sightlines to openings."
            )
            opts = [
                "Increase daylight on exterior walls",
                "Prefer open sightlines to openings",
                "Validate overlaps with the geometry engine",
            ]
        elif "optimize" in lower or "optimise" in lower or "tối ưu" in lower:
            plan = (
                "Plan: Compact circulation, cluster wet rooms, "
                "maximize living/dining adjacency, and validate non-overlapping polygons."
            )
            opts = [
                "Compact circulation paths",
                "Cluster wet rooms for efficient plumbing",
                "Validate overlaps with the geometry engine",
            ]
        elif "bedroom" in lower:
            plan = (
                "Plan: Add a bedroom adjacent to the hallway. "
                "Reduce living room width by 15% and insert a new room node. "
                "Ensure natural lighting via an exterior window."
            )
        else:
            plan = (
                "Plan: Analyze current scene graph, propose spatial improvements, "
                "and validate geometry before export."
            )

        bullets = "\n".join(f"- {item}" for item in opts[:6])
        return f"{plan}\nOptimizations:\n{bullets}\nModel: {self.model}"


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
        and not ln.lower().startswith("optimizations")
        and not ln.lower().startswith("plan:")
        and not ln.lower().startswith("model:")
        and (
            ln[0].isdigit()
            or ln.startswith("Improve")
            or ln.startswith("Preserve")
            or ln.startswith("Validate")
            or ln.startswith("Increase")
            or ln.startswith("Compact")
            or ln.startswith("Reduce")
            or ln.startswith("Create")
            or ln.startswith("Align")
            or ln.startswith("Ensure")
            or ln.startswith("Prefer")
            or ln.startswith("Cluster")
            or ln.startswith("Target")
            or ln.startswith("Respect")
        )
    ]
    if not opts:
        opts = [
            ln
            for ln in lines
            if ln
            and not ln.lower().startswith("optimizations")
            and not ln.lower().startswith("plan:")
            and not ln.lower().startswith("model:")
            and ("room" in ln.lower() or "daylight" in ln.lower())
        ]
    # de-dupe while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for item in opts:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique[:8] or ["No structured optimizations parsed; see full plan text."]


def try_parse_json_block(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None
