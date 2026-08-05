"""FastAPI dependency providers (service layer DI)."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.pipelines.analyze import AnalyzePipeline
from app.services.export_service import ExportService
from app.services.file_service import FileService
from app.services.generate_service import GenerateService
from app.services.scene_graph_service import SceneGraphService


@lru_cache
def _file_service(settings_id: int = 0) -> FileService:
    return FileService(get_settings())


def get_file_service(settings: Settings = Depends(get_settings)) -> FileService:
    return FileService(settings)


def get_scene_graph_service(settings: Settings = Depends(get_settings)) -> SceneGraphService:
    return SceneGraphService(settings)


def get_export_service(
    settings: Settings = Depends(get_settings),
    files: FileService = Depends(get_file_service),
) -> ExportService:
    return ExportService(settings, files)


def get_generate_service(
    settings: Settings = Depends(get_settings),
    files: FileService = Depends(get_file_service),
) -> GenerateService:
    return GenerateService(settings, files)


@lru_cache
def get_analyze_pipeline() -> AnalyzePipeline:
    return AnalyzePipeline()
