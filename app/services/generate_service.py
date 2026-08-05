"""Layout generation / optimization service."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.workflow import AgentWorkflow
from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.llm.reasoning import FloorPlanReasoner
from app.schemas.generate import GenerateRequest, GenerateResponse
from app.services.file_service import FileService
from app.services.scene_graph_service import SceneGraphService


class GenerateService:
    def __init__(self, settings: Settings, files: FileService) -> None:
        self.settings = settings
        self.files = files
        self.scene_graphs = SceneGraphService(settings)
        self.reasoner = FloorPlanReasoner()
        self.agents = AgentWorkflow()

    def _get_graph(self, request: GenerateRequest) -> dict[str, Any]:
        if request.scene_graph:
            return request.scene_graph
        if request.file_id:
            cached = self.scene_graphs.get(request.file_id)
            if cached:
                return cached
        raise ValidationError("Provide scene_graph or a file_id with prior /analyze result")

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        job_id = str(uuid.uuid4())
        graph = self._get_graph(request)
        file_id = request.file_id or "generated"

        if request.use_agents:
            state = await self.agents.run_generate(
                {
                    "file_id": file_id,
                    "scene_graph": graph,
                    "prompt": request.prompt,
                    "requirements": request.requirements,
                }
            )
            updated = state.get("scene_graph") or graph
            self.scene_graphs.save(file_id, updated)
            return GenerateResponse(
                job_id=job_id,
                prompt=request.prompt,
                plan=state.get("plan") or "",
                optimizations=state.get("optimizations") or [],
                updated_scene_graph=updated,
                validation=state.get("validation"),
                agent_trace=state.get("trace") or [],
                export_ready=bool((state.get("validation") or {}).get("is_valid")),
            )

        result = await self.reasoner.reason(
            prompt=request.prompt,
            scene_graph=graph,
            requirements=request.requirements,
        )
        return GenerateResponse(
            job_id=job_id,
            prompt=request.prompt,
            plan=result["plan"],
            optimizations=result["optimizations"],
            updated_scene_graph=graph,
            validation=None,
            agent_trace=[],
            export_ready=False,
        )
