"""Scene graph retrieval."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_file_service, get_scene_graph_service
from app.cad.dxf_parser import DXFParser
from app.core.exceptions import NotFoundError
from app.schemas.scene_graph import SceneGraphResponse
from app.services.file_service import FileService
from app.services.scene_graph_service import SceneGraphService

router = APIRouter()


@router.get("/scene-graph", response_model=SceneGraphResponse)
async def get_scene_graph(
    file_id: str = Query(...),
    files: FileService = Depends(get_file_service),
    graphs: SceneGraphService = Depends(get_scene_graph_service),
) -> SceneGraphResponse:
    cached = graphs.get(file_id)
    if cached:
        return SceneGraphResponse(**cached)

    path = files.resolve_path(file_id)
    if path.suffix.lower() == ".dxf":
        data = DXFParser().to_scene_graph(path, file_id=file_id)
        graphs.save(file_id, data)
        return SceneGraphResponse(**data)

    raise NotFoundError("Scene graph not found. Run /analyze first.")
