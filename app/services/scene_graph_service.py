"""In-memory scene graph cache (swap for Redis/DB in production)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings


class SceneGraphService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cache_dir = settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, file_id: str) -> Path:
        return self.cache_dir / f"{file_id}_scene_graph.json"

    def save(self, file_id: str, scene_graph: dict[str, Any]) -> None:
        self._path(file_id).write_text(json.dumps(scene_graph), encoding="utf-8")

    def get(self, file_id: str) -> dict[str, Any] | None:
        path = self._path(file_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
