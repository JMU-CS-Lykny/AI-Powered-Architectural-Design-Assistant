"""Layout generation / optimization service."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.status import STATUS_ERROR, STATUS_OK, STATUS_START, emit_step
from app.agents.workflow import AgentWorkflow
from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.llm.reasoning import FloorPlanReasoner
from app.llm.requirements import clean_user_text, parse_requirements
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
        emit_step(
            "GenerateService",
            STATUS_START,
            f"file_id={request.file_id} use_agents={request.use_agents}",
        )
        try:
            graph = self._get_graph(request)
        except ValidationError as exc:
            emit_step("GenerateService", STATUS_ERROR, str(exc))
            raise

        file_id = request.file_id or "generated"
        clean_prompt = clean_user_text(request.prompt) or request.prompt.strip()
        clean_requirements = clean_user_text(request.requirements)
        parsed = parse_requirements(clean_requirements, clean_prompt)
        emit_step(
            "GenerateService",
            STATUS_OK,
            f"parsed intents={parsed.intents} nodes={len(graph.get('nodes') or [])}",
        )

        image_path = ""
        if request.file_id:
            try:
                image_path = str(self.files.resolve_path(request.file_id))
            except NotFoundError:
                image_path = ""

        if request.use_agents:
            state = await self.agents.run_generate(
                {
                    "file_id": file_id,
                    "scene_graph": graph,
                    "prompt": clean_prompt,
                    "requirements": clean_requirements,
                    "image_path": image_path,
                }
            )
            updated = state.get("scene_graph") or graph
            self.scene_graphs.save(file_id, updated)
            failed = any((t.get("status") == STATUS_ERROR) for t in (state.get("trace") or []))
            emit_step(
                "GenerateService",
                STATUS_ERROR if failed else STATUS_OK,
                "agent generate finished with errors" if failed else "agent generate finished",
            )
            return GenerateResponse(
                job_id=job_id,
                prompt=clean_prompt,
                plan=state.get("plan") or "",
                optimizations=state.get("optimizations") or [],
                updated_scene_graph=updated,
                validation=state.get("validation"),
                agent_trace=state.get("trace") or [],
                export_ready=bool((state.get("validation") or {}).get("is_valid")),
                parsed_requirements=state.get("parsed_requirements") or parsed.to_dict(),
            )

        emit_step("GenerateService", STATUS_START, "direct reasoner path")
        result = await self.reasoner.reason(
            prompt=clean_prompt,
            scene_graph=graph,
            requirements=clean_requirements,
        )
        emit_step("GenerateService", STATUS_OK, "direct reasoner finished")
        return GenerateResponse(
            job_id=job_id,
            prompt=clean_prompt,
            plan=result["plan"],
            optimizations=result["optimizations"],
            updated_scene_graph=graph,
            validation=None,
            agent_trace=[
                {
                    "agent": "PlannerAgent",
                    "detail": f"opts={len(result.get('optimizations') or [])}",
                    "status": STATUS_OK,
                }
            ],
            export_ready=False,
            parsed_requirements=result.get("parsed_requirements") or parsed.to_dict(),
        )
