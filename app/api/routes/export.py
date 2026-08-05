"""Export SVG / DXF."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.api.deps import get_export_service, get_file_service
from app.schemas.export import ExportRequest, ExportResponse
from app.services.export_service import ExportService
from app.services.file_service import FileService

router = APIRouter()


@router.post("/svg", response_model=ExportResponse)
async def export_svg(
    request: ExportRequest,
    service: ExportService = Depends(get_export_service),
) -> ExportResponse:
    request.format = "svg"
    return service.export(request)


@router.post("/dxf", response_model=ExportResponse)
async def export_dxf(
    request: ExportRequest,
    service: ExportService = Depends(get_export_service),
) -> ExportResponse:
    request.format = "dxf"
    return service.export(request)


@router.get("/download/{filename}")
async def download_export(
    filename: str,
    files: FileService = Depends(get_file_service),
) -> FileResponse:
    file_id, _, fmt = filename.rpartition(".")
    path = files.resolve_export(file_id, fmt)
    media = "image/svg+xml" if fmt == "svg" else "application/octet-stream"
    return FileResponse(
        path,
        media_type=media,
        filename=filename,
        content_disposition_type="inline",
        headers={
            # Help browsers/frontends preview instead of forced-download
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )
