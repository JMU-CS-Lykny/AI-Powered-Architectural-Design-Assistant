"""Scene graph schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class NodeSchema(BaseModel):
    id: str
    type: str
    label: str
    features: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, Any] = Field(default_factory=dict)


class EdgeSchema(BaseModel):
    source: str
    target: str
    relation: str
    weight: float = 1.0
    attributes: dict[str, Any] = Field(default_factory=dict)


class SceneGraphResponse(BaseModel):
    file_id: str
    nodes: list[NodeSchema]
    edges: list[EdgeSchema]
    metadata: dict[str, Any] = Field(default_factory=dict)
    networkx_stats: dict[str, Any] = Field(default_factory=dict)
