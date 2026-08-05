"""Mock OCR for CI / offline demos."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.vision.base import BaseOCR

logger = get_logger(__name__)


class MockOCR(BaseOCR):
    """Returns plausible room labels only (no fake amenity labels)."""

    def _load_model(self) -> None:
        logger.info("mock_ocr_loaded", model=self.model_name)

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        h, w = image.shape[:2]
        labels = [
            ("Living Room", 0.28, 0.28),
            ("Kitchen", 0.68, 0.28),
            ("Bedroom", 0.28, 0.68),
            ("Bath", 0.68, 0.68),
        ]
        results: list[dict[str, Any]] = []
        for text, fx, fy in labels:
            cx, cy = w * fx, h * fy
            results.append(
                {
                    "text": text,
                    "confidence": 0.88,
                    "bbox": [cx - 40, cy - 12, cx + 40, cy + 12],
                    "model": self.model_name,
                }
            )
        logger.info("ocr_results", count=len(results), backend="mock")
        return results
