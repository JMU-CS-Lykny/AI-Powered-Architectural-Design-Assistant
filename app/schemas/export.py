"""Export schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ExportRequest(BaseModel):
    file_id: str | None = None
    scene_graph: dict[str, Any] | None = None
    format: Literal["svg", "dxf"] = "svg"
    scale: float = Field(default=1.0, gt=0)


class ExportResponse(BaseModel):
    file_id: str
    format: str
    path: str
    download_url: str
    metadata: dict[str, Any] = Field(default_factory=dict)
