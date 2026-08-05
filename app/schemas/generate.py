"""Layout generation schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    file_id: str | None = None
    scene_graph: dict[str, Any] | None = None
    prompt: str = Field(
        ...,
        description="Design intent, e.g. 'Optimize this floor plan' or 'Add another bedroom'",
    )
    requirements: str = ""
    use_agents: bool = True


class GenerateResponse(BaseModel):
    job_id: str
    prompt: str
    plan: str
    optimizations: list[str] = Field(default_factory=list)
    updated_scene_graph: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    export_ready: bool = False
