"""Abstract base classes for all vision detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.schemas.common import BoundingBox, Detection


@dataclass
class DetectorConfig:
    """Configuration for a single detector instance."""

    model_name: str
    device: str = "cpu"
    confidence_threshold: float = 0.3
    extra: dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """Replaceable detector interface — SOLID: open for extension."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._loaded = False

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def load(self) -> None:
        """Load model weights / resources (idempotent)."""
        if not self._loaded:
            self._load_model()
            self._loaded = True

    @abstractmethod
    def _load_model(self) -> None:
        """Backend-specific load."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run detection on BGR/RGB numpy image."""

    def __call__(self, image: np.ndarray) -> list[Detection]:
        self.load()
        detections = self.detect(image)
        return [d for d in detections if d.confidence >= self.config.confidence_threshold]


class BaseOCR(ABC):
    """Replaceable OCR interface."""

    def __init__(self, model_name: str, languages: list[str] | None = None) -> None:
        self.model_name = model_name
        self.languages = languages or ["en"]
        self._loaded = False

    def load(self) -> None:
        if not self._loaded:
            self._load_model()
            self._loaded = True

    @abstractmethod
    def _load_model(self) -> None:
        """Backend-specific load."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return list of {text, confidence, bbox}."""

    def __call__(self, image: np.ndarray) -> list[dict[str, Any]]:
        self.load()
        return self.recognize(image)


def bbox_from_xyxy(x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
    return BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))
