"""LangGraph agent workflow (with pure-Python fallback)."""

from __future__ import annotations

from typing import Any

from app.agents.nodes import (
    export_agent,
    geometry_agent,
    graph_agent,
    planner_agent,
    validation_agent,
    vision_agent,
)
from app.agents.state import AgentState
from app.agents.status import STATUS_ERROR, STATUS_OK, STATUS_START, emit_step
from app.core.logging import get_logger

logger = get_logger(__name__)


def _merge(state: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Deep-enough merge for agent state (lists for messages/trace append)."""
    merged = dict(state)
    for key, value in update.items():
        if key in {"messages", "trace"} and isinstance(value, list):
            prev = list(merged.get(key) or [])
            # Nodes return full list already; prefer longer / newer
            merged[key] = value if len(value) >= len(prev) else prev
        else:
            merged[key] = value
    return merged


class AgentWorkflow:
    """
    Image → Vision → Graph → Planner → Geometry → Validation → Export

    Uses LangGraph when installed; otherwise runs the same node sequence.
    """

    def __init__(self) -> None:
        self._graph = self._build_langgraph()

    def _build_langgraph(self) -> Any | None:
        try:
            from langgraph.graph import END, StateGraph  # type: ignore

            workflow = StateGraph(dict)

            async def _vision(state: dict) -> dict:
                return dict(vision_agent(state))  # type: ignore[arg-type]

            async def _graph(state: dict) -> dict:
                return dict(graph_agent(state))  # type: ignore[arg-type]

            async def _planner(state: dict) -> dict:
                return dict(await planner_agent(state))  # type: ignore[arg-type]

            async def _geometry(state: dict) -> dict:
                return dict(geometry_agent(state))  # type: ignore[arg-type]

            async def _validation(state: dict) -> dict:
                return dict(validation_agent(state))  # type: ignore[arg-type]

            async def _export(state: dict) -> dict:
                return dict(export_agent(state))  # type: ignore[arg-type]

            workflow.add_node("vision", _vision)
            workflow.add_node("graph", _graph)
            workflow.add_node("planner", _planner)
            workflow.add_node("geometry", _geometry)
            workflow.add_node("validation", _validation)
            workflow.add_node("export", _export)

            workflow.set_entry_point("vision")
            workflow.add_edge("vision", "graph")
            workflow.add_edge("graph", "planner")
            workflow.add_edge("planner", "geometry")
            workflow.add_edge("geometry", "validation")
            workflow.add_edge("validation", "export")
            workflow.add_edge("export", END)
            compiled = workflow.compile()
            logger.info("langgraph_workflow_compiled")
            return compiled
        except Exception as exc:  # noqa: BLE001
            logger.warning("langgraph_unavailable_using_fallback", error=str(exc))
            return None

    async def run(self, state: AgentState) -> AgentState:
        initial: AgentState = {
            **state,
            "messages": list(state.get("messages") or []),
            "trace": list(state.get("trace") or []),
            "status": "running",
        }
        emit_step(
            "Pipeline",
            STATUS_START,
            f"analyze file_id={state.get('file_id')} image={state.get('image_path')}",
        )

        if self._graph is not None:
            try:
                result = await self._graph.ainvoke(dict(initial))
                # LangGraph can drop list keys — require amenity/vision arrays too
                has_vision = bool(result.get("rooms") or result.get("scene_graph"))
                has_amenities = any(result.get(k) for k in ("cars", "pools", "furniture")) or bool(
                    result.get("scene_graph")
                )
                if (
                    result.get("validation") is not None
                    and result.get("scene_graph")
                    and has_vision
                    and has_amenities
                ):
                    # Re-attach vision lists if LangGraph dropped them but graph has nodes
                    result = self._hydrate_from_scene_graph(result)
                    emit_step("Pipeline", STATUS_OK, "analyze via LangGraph completed")
                    return result  # type: ignore[return-value]
                logger.warning("langgraph_incomplete_state_using_fallback")
                emit_step("Pipeline", "warn", "LangGraph incomplete — using Python fallback")
            except Exception as exc:  # noqa: BLE001
                logger.warning("langgraph_invoke_failed_fallback", error=str(exc))
                emit_step("Pipeline", "warn", f"LangGraph failed ({exc}) — fallback")

        fallback = await self._run_fallback(initial)
        emit_step("Pipeline", STATUS_OK, "analyze via fallback completed")
        return self._hydrate_from_scene_graph(dict(fallback))  # type: ignore[return-value]

    @staticmethod
    def _hydrate_from_scene_graph(state: dict[str, Any]) -> dict[str, Any]:
        """Fill missing detection lists from scene-graph node types."""
        sg = state.get("scene_graph") or {}
        nodes = sg.get("nodes") or []

        def collect(node_type: str) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            for node in nodes:
                if node.get("type") != node_type:
                    continue
                bbox = (node.get("geometry") or {}).get("bbox") or {}
                if not bbox:
                    continue
                feats = node.get("features") or {}
                items.append(
                    {
                        "label": node.get("label") or node_type,
                        "confidence": float(feats.get("confidence", 0.5) or 0.5),
                        "bbox": bbox,
                        "polygon": (node.get("geometry") or {}).get("polygon"),
                        "attributes": {"source": "scene_graph"},
                    }
                )
            return items

        for key, ntype in (
            ("rooms", "room"),
            ("walls", "wall"),
            ("doors", "door"),
            ("windows", "window"),
            ("cars", "car"),
            ("pools", "pool"),
            ("furniture", "furniture"),
        ):
            if not state.get(key):
                state[key] = collect(ntype)
        return state

    async def _run_fallback(self, state: AgentState) -> AgentState:
        current: dict[str, Any] = dict(state)
        current = _merge(current, dict(vision_agent(current)))  # type: ignore[arg-type]
        current = _merge(current, dict(graph_agent(current)))  # type: ignore[arg-type]
        current = _merge(current, dict(await planner_agent(current)))  # type: ignore[arg-type]
        current = _merge(current, dict(geometry_agent(current)))  # type: ignore[arg-type]
        current = _merge(current, dict(validation_agent(current)))  # type: ignore[arg-type]
        current = _merge(current, dict(export_agent(current)))  # type: ignore[arg-type]
        return current  # type: ignore[return-value]

    async def run_generate(self, state: AgentState) -> AgentState:
        """Generation path: re-run Vision + Graph when an image is available."""
        emit_step(
            "Pipeline",
            STATUS_START,
            f"generate file_id={state.get('file_id')} prompt={(state.get('prompt') or '')[:60]!r}",
        )
        image_path = state.get("image_path") or ""
        if not state.get("scene_graph") and not image_path:
            emit_step("Pipeline", "warn", "no scene_graph or image — falling back to full analyze")
            return await self.run(state)

        current: dict[str, Any] = {
            **state,
            "messages": list(state.get("messages") or []),
            "trace": list(state.get("trace") or []),
            "status": "running",
        }
        try:
            # Always execute Vision + Graph (no skip) when image is present.
            if image_path:
                current = _merge(current, dict(vision_agent(current)))  # type: ignore[arg-type]
                if current.get("status", "").endswith("_failed"):
                    emit_step("Pipeline", STATUS_ERROR, "generate stopped after vision failure")
                    return current  # type: ignore[return-value]
                current = _merge(current, dict(graph_agent(current)))  # type: ignore[arg-type]
                if current.get("status", "").endswith("_failed"):
                    emit_step("Pipeline", STATUS_ERROR, "generate stopped after graph failure")
                    return current  # type: ignore[return-value]
            elif not current.get("scene_graph"):
                emit_step("Pipeline", STATUS_ERROR, "missing image_path and scene_graph")
                return current  # type: ignore[return-value]

            current = _merge(current, dict(await planner_agent(current)))  # type: ignore[arg-type]
            if current.get("status", "").endswith("_failed"):
                emit_step("Pipeline", STATUS_ERROR, "generate stopped after planner failure")
                return current  # type: ignore[return-value]
            current = _merge(current, dict(geometry_agent(current)))  # type: ignore[arg-type]
            if current.get("status", "").endswith("_failed"):
                emit_step("Pipeline", STATUS_ERROR, "generate stopped after geometry failure")
                return current  # type: ignore[return-value]
            current = _merge(current, dict(validation_agent(current)))  # type: ignore[arg-type]
            current = _merge(current, dict(export_agent(current)))  # type: ignore[arg-type]
            failed = any(
                (t.get("status") == STATUS_ERROR) for t in (current.get("trace") or [])
            )
            emit_step(
                "Pipeline",
                STATUS_ERROR if failed else STATUS_OK,
                "generate completed with errors" if failed else "generate completed",
            )
            return current  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001
            emit_step("Pipeline", STATUS_ERROR, f"generate crashed: {exc}")
            current["error"] = str(exc)
            current["status"] = "generate_failed"
            return current  # type: ignore[return-value]
