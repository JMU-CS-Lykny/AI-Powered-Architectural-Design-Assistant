"""Analyze floor plans."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_analyze_pipeline, get_file_service, get_scene_graph_service
from app.cad.dxf_parser import DXFParser
from app.pipelines.analyze import AnalyzePipeline
from app.schemas.common import JobStatus
from app.schemas.upload import AnalyzeRequest, AnalyzeResponse
from app.services.file_service import FileService
from app.services.scene_graph_service import SceneGraphService

router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    request: AnalyzeRequest,
    files: FileService = Depends(get_file_service),
    pipeline: AnalyzePipeline = Depends(get_analyze_pipeline),
    graphs: SceneGraphService = Depends(get_scene_graph_service),
) -> AnalyzeResponse:
    path = files.resolve_path(request.file_id)

    if path.suffix.lower() == ".dxf":
        schema = DXFParser().to_scene_graph(path, file_id=request.file_id)
        graphs.save(request.file_id, schema)
        return AnalyzeResponse(
            job_id=request.file_id,
            status=JobStatus.COMPLETED,
            file_id=request.file_id,
            scene_graph=schema,
            messages=["DXF parsed into scene graph."],
        )

    result = await pipeline.run(
        file_id=request.file_id,
        image_path=path,
        requirements=request.requirements,
        run_ocr=request.run_ocr,
        run_gnn=request.run_gnn,
        run_agents=request.run_agents,
    )
    if result.scene_graph:
        graphs.save(request.file_id, result.scene_graph)
    return result
