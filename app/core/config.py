"""Application settings loaded from environment / .env (no hardcoded paths)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration via pydantic-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AI Architectural Design Assistant"
    app_env: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    secret_key: str = "change-me-in-production"

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:3000"

    storage_root: Path = Path("./storage")
    upload_dir: Path = Path("./storage/uploads")
    export_dir: Path = Path("./storage/exports")
    cache_dir: Path = Path("./storage/cache")
    model_dir: Path = Path("./storage/models")
    config_path: Path = Path("./configs/default.yaml")

    database_url: str = "postgresql+asyncpg://arch:arch@localhost:5432/arch_assistant"
    database_url_sync: str = "postgresql://arch:arch@localhost:5432/arch_assistant"

    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    vision_backend: str = "opencv_heuristic"
    room_detector_model: str = "heuristic_room_v1"
    wall_detector_model: str = "heuristic_wall_v1"
    door_detector_model: str = "heuristic_door_v1"
    window_detector_model: str = "heuristic_window_v1"
    car_detector_model: str = "heuristic_car_v1"
    pool_detector_model: str = "heuristic_pool_v1"
    furniture_detector_model: str = "heuristic_furniture_v1"
    ocr_backend: str = "mock"
    ocr_model: str = "paddleocr_v4"
    device: str = "cpu"

    gnn_model: str = "gcn"
    gnn_checkpoint: str = ""
    gnn_hidden_dim: int = 64
    gnn_num_layers: int = 3

    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    agent_max_steps: int = 12
    agent_timeout_seconds: int = 120

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        """Create storage directories if missing."""
        for path in (
            self.storage_root,
            self.upload_dir,
            self.export_dir,
            self.cache_dir,
            self.model_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton for dependency injection."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    """Load pipeline YAML config; falls back to empty dict if missing."""
    settings = get_settings()
    cfg_path = path or settings.config_path
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def get_nested(config: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Safe nested dict lookup."""
    node: Any = config
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node