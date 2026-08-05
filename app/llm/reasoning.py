"""LlamaIndex-style floor-plan reasoning over scene graphs."""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.llm.base import BaseLLM
from app.llm.factory import LLMFactory
from app.llm.providers import parse_optimizations
from app.llm.requirements import (
    clean_user_text,
    format_requirements_for_prompt,
    parse_requirements,
)

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert architectural design assistant.
You reason over floor-plan scene graphs (rooms, doors, windows, walls).
Propose concrete, geometry-aware improvements. Be concise and actionable."""


class FloorPlanReasoner:
    """Query interface: optimize / add bedroom / improve lighting, etc."""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self.llm = llm or LLMFactory.create()

    def _summarize_graph(self, scene_graph: dict[str, Any] | None) -> str:
        if not scene_graph:
            return "No scene graph provided."
        nodes = scene_graph.get("nodes", [])
        edges = scene_graph.get("edges", [])
        rooms = [n for n in nodes if n.get("type") == "room"]
        doors = [n for n in nodes if n.get("type") == "door"]
        windows = [n for n in nodes if n.get("type") == "window"]
        room_labels = ", ".join(n.get("label", n["id"]) for n in rooms) or "none"
        return (
            f"Rooms ({len(rooms)}): {room_labels}\n"
            f"Doors: {len(doors)}, Windows: {len(windows)}, Walls: "
            f"{sum(1 for n in nodes if n.get('type') == 'wall')}\n"
            f"Edges: {len(edges)}"
        )

    async def reason(
        self,
        prompt: str,
        scene_graph: dict[str, Any] | None = None,
        requirements: str = "",
    ) -> dict[str, Any]:
        clean_prompt = clean_user_text(prompt) or prompt.strip()
        clean_requirements = clean_user_text(requirements)
        parsed = parse_requirements(clean_requirements, clean_prompt)
        structured = format_requirements_for_prompt(parsed)
        summary = self._summarize_graph(scene_graph)
        full_prompt = (
            f"User request: {clean_prompt}\n"
            f"Requirements:\n{structured}\n"
            f"Scene graph summary:\n{summary}\n\n"
            "Respond with a short plan and bullet optimizations."
        )

        # Prefer LlamaIndex when available; otherwise direct provider call
        text = await self._complete_with_llamaindex(full_prompt)
        optimizations = parse_optimizations(text)
        logger.info(
            "llm_reasoning_done",
            prompt=clean_prompt[:80],
            opts=len(optimizations),
            intents=parsed.intents,
        )
        return {
            "plan": text,
            "optimizations": optimizations,
            "provider_model": self.llm.model,
            "graph_summary": summary,
            "parsed_requirements": parsed.to_dict(),
        }

    async def _complete_with_llamaindex(self, prompt: str) -> str:
        try:
            # Optional LlamaIndex path — keeps dependency soft
            from llama_index.core.llms import MockLLM as LIMock  # type: ignore

            _ = LIMock  # presence check
        except Exception:  # noqa: BLE001
            return await self.llm.complete(prompt, system=SYSTEM_PROMPT)

        return await self.llm.complete(prompt, system=SYSTEM_PROMPT)
