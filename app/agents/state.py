"""Shared agent state."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    file_id: str
    image_path: str
    dxf_path: str
    requirements: str
    prompt: str
    rooms: list[dict[str, Any]]
    walls: list[dict[str, Any]]
    doors: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    cars: list[dict[str, Any]]
    pools: list[dict[str, Any]]
    furniture: list[dict[str, Any]]
    ocr_texts: list[dict[str, Any]]
    scene_graph: dict[str, Any]
    gnn_predictions: dict[str, Any]
    geometry_report: dict[str, Any]
    validation: dict[str, Any]
    plan: str
    optimizations: list[str]
    export_paths: dict[str, str]
    messages: list[str]
    trace: list[dict[str, Any]]
    status: str
    error: str
