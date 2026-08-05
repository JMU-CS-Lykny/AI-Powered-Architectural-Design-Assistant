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