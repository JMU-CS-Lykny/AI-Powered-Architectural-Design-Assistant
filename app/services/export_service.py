"""SVG / DXF export service."""

from __future__ import annotations

import uuid
from typing import Any

from app.cad.dxf_export import DXFExporter
from app.cad.dxf_parser import DXFParser
from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.geometry.svg_export import SVGExporter
from app.schemas.export import ExportRequest, ExportResponse
from app.services.file_service import FileService
from app.services.scene_graph_service import SceneGraphService


class ExportService:
    def __init__(self, settings: Settings, files: FileService) -> None:
        self.settings = settings
        self.files = files
        self.svg = SVGExporter()
        self.dxf = DXFExporter()
        self.dxf_parser = DXFParser()
        self.scene_graphs = SceneGraphService(settings)

    def _resolve_graph(self, request: ExportRequest) -> dict[str, Any]:
        if request.scene_graph:
            return request.scene_graph
        if not request.file_id:
            raise ValidationError("Provide file_id or scene_graph")
        cached = self.scene_graphs.get(request.file_id)
        if cached:
            return cached
        path = self.files.resolve_path(request.file_id)
        if path.suffix.lower() == ".dxf":
            return self.dxf_parser.to_scene_graph(path, file_id=request.file_id)
        raise ValidationError("No scene graph available; run /analyze first")

    def export(self, request: ExportRequest) -> ExportResponse:
        graph = self._resolve_graph(request)
        file_id = request.file_id or str(uuid.uuid4())
        out = self.settings.export_dir / f"{file_id}.{request.format}"
        image_path = None
        if request.file_id:
            try:
                candidate = self.files.resolve_path(request.file_id)
                if candidate.suffix.lower() != ".dxf":
                    image_path = candidate
            except Exception:  # noqa: BLE001
                image_path = None
        if request.format == "svg":
            self.svg.export(graph, out, scale=request.scale, image_path=image_path)
        else:
            self.dxf.export(graph, out, scale=request.scale)

        return ExportResponse(
            file_id=file_id,
            format=request.format,
            path=str(out),
            download_url=f"/api/v1/export/download/{file_id}.{request.format}",
            metadata={"nodes": len(graph.get("nodes", [])), "edges": len(graph.get("edges", []))},
        )
