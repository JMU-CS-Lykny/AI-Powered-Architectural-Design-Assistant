"""Upload endpoints for floor-plan images and DXF."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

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
