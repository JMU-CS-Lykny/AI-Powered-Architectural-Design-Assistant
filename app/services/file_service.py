"""File upload / storage service."""

from __future__ import annotations

import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.schemas.upload import UploadResponse


class FileService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    async def save_upload(self, file: UploadFile, kind: str = "image") -> UploadResponse:
        if not file.filename:
            raise ValidationError("Missing filename")

        suffix = Path(file.filename).suffix.lower()
        allowed_image = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        allowed_dxf = {".dxf"}
        if kind == "image" and suffix not in allowed_image:
            raise ValidationError(f"Unsupported image type: {suffix}")
        if kind == "dxf" and suffix not in allowed_dxf:
            raise ValidationError(f"Unsupported CAD type: {suffix}")

        file_id = str(uuid.uuid4())
        dest = self.settings.upload_dir / f"{file_id}{suffix}"
        size = 0
        async with aiofiles.open(dest, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                await out.write(chunk)

        return UploadResponse(
            file_id=file_id,
            filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
            path=str(dest),
            size_bytes=size,
        )

    def resolve_path(self, file_id: str) -> Path:
        matches = list(self.settings.upload_dir.glob(f"{file_id}.*"))
        if not matches:
            raise NotFoundError(f"File not found: {file_id}")
        return matches[0]

    def resolve_export(self, file_id: str, fmt: str) -> Path:
        path = self.settings.export_dir / f"{file_id}.{fmt}"
        if not path.exists():
            raise NotFoundError(f"Export not found: {file_id}.{fmt}")
        return path
