"""Shared pytest fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Force test-friendly env before app import
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("DEVICE", "cpu")
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("VISION_BACKEND", "opencv_heuristic")
os.environ.setdefault("OCR_BACKEND", "mock")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")


@pytest.fixture
def sample_floorplan(tmp_path: Path) -> Path:
    img = np.ones((400, 600, 3), dtype=np.uint8) * 245
    cv2.rectangle(img, (30, 30), (290, 190), (210, 210, 210), -1)
    cv2.rectangle(img, (310, 30), (570, 190), (200, 200, 200), -1)
    cv2.rectangle(img, (30, 210), (290, 370), (195, 195, 195), -1)
    cv2.rectangle(img, (310, 210), (570, 370), (185, 185, 185), -1)
    cv2.rectangle(img, (20, 20), (580, 380), (40, 40, 40), 3)
    path = tmp_path / "floorplan.png"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("APP_ENV", "test")

    from app.core.config import get_settings

    get_settings.cache_clear()
    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()
