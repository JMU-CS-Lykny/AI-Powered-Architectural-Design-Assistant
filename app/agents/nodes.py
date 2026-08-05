"""Individual agent nodes for the design workflow."""

from __future__ import annotations

from typing import Any

from app.agents.state import AgentState
from app.agents.tools import (
    tool_build_graph,
    tool_export,
    tool_geometry,
    tool_plan,
    tool_run_vision,
    tool_validate,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


def _trace(state: AgentState, agent: str, detail: str) -> list[dict[str, Any]]:
    trace = list(state.get("trace") or [])
    trace.append({"agent": agent, "detail": detail, "status": "ok"})
    return trace


def vision_agent(state: AgentState) -> AgentState:
    """Vision Agent: room/wall/door/window detection + OCR."""
    path = state.get("image_path") or ""
    result = tool_run_vision(path)
    messages = list(state.get("messages") or [])
    messages.append("Vision Agent completed detections.")
    return {
        **state,
        **result,
        "messages": messages,
        "trace": _trace(state, "VisionAgent", f"image={path}"),
        "status": "vision_done",
    }


def graph_agent(state: AgentState) -> AgentState:
    """Graph Agent: scene graph + GNN inference."""
    result = tool_build_graph(
        rooms=state.get("rooms") or [],
        walls=state.get("walls") or [],
        doors=state.get("doors") or [],
        windows=state.get("windows") or [],
        ocr_texts=state.get("ocr_texts") or [],
        file_id=state.get("file_id") or "",
        cars=state.get("cars") or [],
        pools=state.get("pools") or [],
        furniture=state.get("furniture") or [],
    )
    messages = list(state.get("messages") or [])
    messages.append("Graph Agent built scene graph and ran GNN.")
    return {
        **state,
        "scene_graph": result["scene_graph"],
        "gnn_predictions": result["gnn_predictions"],
        "messages": messages,
        "trace": _trace(state, "GraphAgent", str(result.get("pyg_summary"))),
        "status": "graph_done",
    }


async def planner_agent(state: AgentState) -> AgentState:
    """Planner Agent: LLM reasoning over requirements."""
    prompt = state.get("prompt") or state.get("requirements") or "Optimize this floor plan"
    result = await tool_plan(
        prompt=prompt,
        scene_graph=state.get("scene_graph") or {},
        requirements=state.get("requirements") or "",
    )
    messages = list(state.get("messages") or [])
    messages.append("Planner Agent produced a design plan.")
    return {
        **state,
        "plan": result.get("plan", ""),
        "optimizations": result.get("optimizations", []),
        "messages": messages,
        "trace": _trace(state, "PlannerAgent", prompt[:120]),
        "status": "plan_done",
    }


def geometry_agent(state: AgentState) -> AgentState:
    """Geometry Agent: Shapely analysis."""
    report = tool_geometry(state.get("scene_graph") or {})
    messages = list(state.get("messages") or [])
    messages.append("Geometry Agent analyzed layout.")
    return {
        **state,
        "geometry_report": report,
        "messages": messages,
        "trace": _trace(state, "GeometryAgent", f"valid={report.get('is_valid_layout')}"),
        "status": "geometry_done",
    }


def validation_agent(state: AgentState) -> AgentState:
    """Validation Agent: accept/reject layout."""
    validation = tool_validate(state.get("geometry_report") or {})
    messages = list(state.get("messages") or [])
    messages.append(
        "Validation Agent accepted layout."
        if validation.get("is_valid")
        else "Validation Agent found issues."
    )
    return {
        **state,
        "validation": validation,
        "messages": messages,
        "trace": _trace(state, "ValidationAgent", str(validation.get("is_valid"))),
        "status": "validation_done",
    }


def export_agent(state: AgentState) -> AgentState:
    """Export Agent: SVG + DXF."""
    file_id = state.get("file_id") or "export"
    paths = tool_export(state.get("scene_graph") or {}, file_id=file_id)
    messages = list(state.get("messages") or [])
    messages.append("Export Agent wrote SVG and DXF.")
    return {
        **state,
        "export_paths": paths,
        "messages": messages,
        "trace": _trace(state, "ExportAgent", str(paths)),
        "status": "completed",
    }
