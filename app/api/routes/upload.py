"""Upload endpoints for floor-plan images and DXF."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import get_file_service
from app.schemas.upload import UploadResponse
from app.services.file_service import FileService

router = APIRouter()


@router.post("/image", response_model=UploadResponse)
async def upload_image(
    file: UploadFile = File(...),
    files: FileService = Depends(get_file_service),
) -> UploadResponse:
    return await files.save_upload(file, kind="image")


@router.post("/dxf", response_model=UploadResponse)
async def upload_dxf(
    file: UploadFile = File(...),
    files: FileService = Depends(get_file_service),
) -> UploadResponse:
    return await files.save_upload(file, kind="dxf")


@router.get("/file/{file_id}")
async def get_uploaded_file(
    file_id: str,
    files: FileService = Depends(get_file_service),
) -> FileResponse:
    """Serve the original uploaded floor-plan image for previews."""
    path = files.resolve_path(file_id)
    media = "application/octet-stream"
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        media = "image/jpeg"
    elif suffix == ".png":
        media = "image/png"
    elif suffix == ".webp":
        media = "image/webp"
    elif suffix == ".bmp":
        media = "image/bmp"
    elif suffix == ".dxf":
        media = "application/dxf"
    return FileResponse(
        path,
        media_type=media,
        filename=path.name,
        content_disposition_type="inline",
        headers={
            "Cache-Control": "public, max-age=3600",
            "Access-Control-Allow-Origin": "*",
        },
    )
