"""Individual agent nodes for the design workflow."""

from __future__ import annotations

from app.agents.state import AgentState
from app.agents.status import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_START,
    STATUS_WARN,
    append_message,
    append_trace,
    count_summary,
    emit_step,
)
from app.agents.tools import (
    tool_build_graph,
    tool_export,
    tool_geometry,
    tool_plan,
    tool_run_vision,
    tool_validate,
)
from app.core.logging import get_logger
from app.geometry.engine import GeometryEngine
from app.geometry.layout_apply import apply_design_requirements
from app.llm.requirements import parse_requirements

logger = get_logger(__name__)


def vision_agent(state: AgentState) -> AgentState:
    """Vision Agent: room/wall/door/window detection + OCR."""
    step = "VisionAgent"
    path = state.get("image_path") or ""
    emit_step(step, STATUS_START, f"detect image={path or '(none)'}")
    try:
        result = tool_run_vision(path)
        detail = count_summary(
            rooms=len(result.get("rooms") or []),
            walls=len(result.get("walls") or []),
            doors=len(result.get("doors") or []),
            windows=len(result.get("windows") or []),
            cars=len(result.get("cars") or []),
            pools=len(result.get("pools") or []),
            furniture=len(result.get("furniture") or []),
            ocr=len(result.get("ocr_texts") or []),
        )
        status = STATUS_WARN if not (result.get("rooms") or result.get("walls")) else STATUS_OK
        msg = emit_step(step, status, f"detections complete ({detail})")
        messages = append_message(state, msg)
        return {
            **state,
            **result,
            "messages": messages,
            "trace": append_trace(state, step, detail, status),
            "status": "vision_done",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "vision_failed",
            "error": str(exc),
        }


def graph_agent(state: AgentState) -> AgentState:
    """Graph Agent: scene graph + GNN inference."""
    step = "GraphAgent"
    emit_step(
        step,
        STATUS_START,
        count_summary(
            rooms=len(state.get("rooms") or []),
            walls=len(state.get("walls") or []),
            doors=len(state.get("doors") or []),
            windows=len(state.get("windows") or []),
        ),
    )
    try:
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
        sg = result.get("scene_graph") or {}
        nodes = len(sg.get("nodes") or [])
        edges = len(sg.get("edges") or [])
        detail = f"nodes={nodes}, edges={edges}, pyg={result.get('pyg_summary')}"
        status = STATUS_WARN if nodes == 0 else STATUS_OK
        msg = emit_step(step, status, f"scene graph built ({detail})")
        return {
            **state,
            "scene_graph": result["scene_graph"],
            "gnn_predictions": result["gnn_predictions"],
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, detail, status),
            "status": "graph_done",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "graph_failed",
            "error": str(exc),
        }


async def planner_agent(state: AgentState) -> AgentState:
    """Planner Agent: LLM reasoning over requirements."""
    step = "PlannerAgent"
    prompt = state.get("prompt") or state.get("requirements") or "Optimize this floor plan"
    requirements = state.get("requirements") or ""
    emit_step(step, STATUS_START, f"prompt={prompt[:80]!r} requirements={requirements[:80]!r}")
    try:
        result = await tool_plan(
            prompt=prompt,
            scene_graph=state.get("scene_graph") or {},
            requirements=requirements,
        )
        parsed = result.get("parsed_requirements") or {}
        intents = parsed.get("intents") if isinstance(parsed, dict) else None
        detail = count_summary(
            opts=len(result.get("optimizations") or []),
            intents=intents,
            plan_chars=len(result.get("plan") or ""),
        )
        status = STATUS_WARN if not result.get("plan") else STATUS_OK
        msg = emit_step(step, status, f"plan ready ({detail})")
        return {
            **state,
            "plan": result.get("plan", ""),
            "optimizations": result.get("optimizations", []),
            "parsed_requirements": parsed,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, detail, status),
            "status": "plan_done",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "plan_failed",
            "error": str(exc),
        }


def geometry_agent(state: AgentState) -> AgentState:
    """Geometry Agent: apply design intents then Shapely analysis."""
    step = "GeometryAgent"
    prompt = state.get("prompt") or ""
    requirements = state.get("requirements") or ""
    graph = state.get("scene_graph") or {}
    emit_step(
        step,
        STATUS_START,
        count_summary(nodes=len(graph.get("nodes") or []), has_requirements=bool(requirements)),
    )
    try:
        parsed = parse_requirements(requirements, prompt)
        should_apply = bool(parsed.intents) and (
            not state.get("image_path") or bool(requirements.strip())
        )
        layout_mode = None
        if should_apply:
            graph = apply_design_requirements(graph, requirements=requirements, prompt=prompt)
            layout_mode = (graph.get("metadata") or {}).get("layout_mode")
        # Vision watershed / bbox rooms often overlap — carve them before validation.
        graph = GeometryEngine().resolve_overlaps_in_scene_graph(graph)
        report = tool_geometry(graph)
        valid = bool(report.get("is_valid_layout"))
        detail = count_summary(
            valid=valid,
            rooms=report.get("room_count"),
            overlaps=len(report.get("overlaps") or []),
            layout=layout_mode or (graph.get("metadata") or {}).get("layout_mode") or "none",
            overlap_fixes=(graph.get("metadata") or {}).get("overlap_fixes"),
        )
        status = STATUS_OK if valid else STATUS_WARN
        msg = emit_step(step, status, f"geometry analyzed ({detail})")
        messages = append_message(state, msg)
        return {
            **state,
            "scene_graph": graph,
            "geometry_report": report,
            "parsed_requirements": parsed.to_dict(),
            "messages": messages,
            "trace": append_trace(state, step, detail, status),
            "status": "geometry_done",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "geometry_failed",
            "error": str(exc),
        }


def validation_agent(state: AgentState) -> AgentState:
    """Validation Agent: accept/reject layout."""
    step = "ValidationAgent"
    emit_step(step, STATUS_START, "validate geometry report")
    try:
        validation = tool_validate(state.get("geometry_report") or {})
        ok = bool(validation.get("is_valid"))
        detail = count_summary(
            is_valid=ok,
            overlaps=len(validation.get("overlaps") or []),
            rooms=validation.get("room_count"),
        )
        status = STATUS_OK if ok else STATUS_WARN
        msg = emit_step(
            step,
            status,
            "layout accepted" if ok else f"layout issues ({detail})",
        )
        return {
            **state,
            "validation": validation,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, detail, status),
            "status": "validation_done",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "validation_failed",
            "error": str(exc),
        }


def export_agent(state: AgentState) -> AgentState:
    """Export Agent: SVG + DXF."""
    step = "ExportAgent"
    file_id = state.get("file_id") or "export"
    emit_step(step, STATUS_START, f"export file_id={file_id}")
    try:
        paths = tool_export(
            state.get("scene_graph") or {},
            file_id=file_id,
            image_path=state.get("image_path"),
        )
        detail = f"svg={paths.get('svg')}, dxf={paths.get('dxf')}"
        status = STATUS_OK if paths.get("svg") else STATUS_WARN
        msg = emit_step(step, status, f"wrote exports ({detail})")
        return {
            **state,
            "export_paths": paths,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, detail, status),
            "status": "completed",
        }
    except Exception as exc:  # noqa: BLE001
        msg = emit_step(step, STATUS_ERROR, f"failed: {exc}")
        return {
            **state,
            "messages": append_message(state, msg),
            "trace": append_trace(state, step, str(exc), STATUS_ERROR),
            "status": "export_failed",
            "error": str(exc),
        }
