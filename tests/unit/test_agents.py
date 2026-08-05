"""Agent workflow tests."""

from __future__ import annotations

import pytest
from app.agents.workflow import AgentWorkflow


@pytest.mark.asyncio
async def test_agent_workflow_fallback(tmp_path, sample_floorplan):
    wf = AgentWorkflow()
    state = await wf.run(
        {
            "file_id": "job1",
            "image_path": str(sample_floorplan),
            "requirements": "Add another bedroom",
            "prompt": "Optimize this floor plan",
        }
    )
    assert state.get("scene_graph")
    assert state.get("plan")
    assert state.get("validation") is not None
    assert state.get("export_paths")
    agents = {t["agent"] for t in state.get("trace") or []}
    assert "VisionAgent" in agents
    assert "ExportAgent" in agents


@pytest.mark.asyncio
async def test_generate_reruns_vision_and_graph(tmp_path, sample_floorplan):
    wf = AgentWorkflow()
    analyzed = await wf.run(
        {
            "file_id": "job-gen",
            "image_path": str(sample_floorplan),
            "requirements": "3 bedrooms, improve natural lighting",
            "prompt": "Optimize this floor plan",
        }
    )
    graph = analyzed["scene_graph"]
    assert graph

    generated = await wf.run_generate(
        {
            "file_id": "job-gen",
            "image_path": str(sample_floorplan),
            "scene_graph": graph,
            "requirements": "Thiết kế căn hộ 100m², 3 phòng ngủ, tối ưu ánh sáng tự nhiên.",
            "prompt": "Optimize this floor plan",
        }
    )
    by_agent = {t["agent"]: t for t in (generated.get("trace") or [])}
    assert "VisionAgent" in by_agent
    assert "GraphAgent" in by_agent
    assert by_agent["VisionAgent"]["status"] == "ok"
    assert by_agent["GraphAgent"]["status"] == "ok"
    assert "skipped" not in (by_agent["VisionAgent"].get("detail") or "").lower()
    assert "skipped" not in (by_agent["GraphAgent"].get("detail") or "").lower()
    assert "PlannerAgent" in by_agent
    assert "ExportAgent" in by_agent
