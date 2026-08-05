"""Upload and analyze schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import Detection, JobStatus


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    content_type: str
    path: str
    size_bytes: int


class AnalyzeRequest(BaseModel):
    file_id: str
    requirements: str = Field(
        ...,
        min_length=1,
        description="Natural language design requirements (required), e.g. '3 bedrooms, open kitchen'",
    )
    run_ocr: bool = True
    run_gnn: bool = True
    run_agents: bool = False


class AnalyzeResponse(BaseModel):
    job_id: str
    status: JobStatus
    file_id: str
    rooms: list[Detection] = Field(default_factory=list)
    walls: list[Detection] = Field(default_factory=list)
    doors: list[Detection] = Field(default_factory=list)
    windows: list[Detection] = Field(default_factory=list)
    cars: list[Detection] = Field(default_factory=list)
    pools: list[Detection] = Field(default_factory=list)
    furniture: list[Detection] = Field(default_factory=list)
    ocr_texts: list[dict[str, Any]] = Field(default_factory=list)
    scene_graph: dict[str, Any] | None = None
    gnn_predictions: dict[str, Any] | None = None
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)
