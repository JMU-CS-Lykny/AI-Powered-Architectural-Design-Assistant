"""Mock OCR for CI / offline demos — dual-floor plan aware labels."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.logging import get_logger
from app.vision.base import BaseOCR

logger = get_logger(__name__)


class MockOCR(BaseOCR):
    """Emit plausible room/amenity labels for single or dual floor plans.

    When PaddleOCR is unavailable, place vocabulary labels using plan layout
    heuristics so car/furniture/room naming still works for demos.
    """

    def _load_model(self) -> None:
        logger.info("mock_ocr_loaded", model=self.model_name)

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        dual = w >= h * 1.15
        specs = self._dual_floor_labels() if dual else self._single_floor_labels()

        results: list[dict[str, Any]] = []
        for text, fx, fy, tw, th in specs:
            cx, cy = w * fx, h * fy
            bw, bh = w * tw, h * th
            results.append(
                {
                    "text": text,
                    "confidence": 0.86,
                    "bbox": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                    "model": self.model_name,
                }
            )
        logger.info("ocr_results", count=len(results), backend="mock", dual=dual)
        return results

    @staticmethod
    def _single_floor_labels() -> list[tuple[str, float, float, float, float]]:
        return [
            ("Living Room", 0.28, 0.30, 0.16, 0.06),
            ("Kitchen", 0.70, 0.28, 0.14, 0.06),
            ("Bedroom", 0.28, 0.70, 0.14, 0.06),
            ("Bath", 0.70, 0.70, 0.12, 0.06),
        ]

    @staticmethod
    def _dual_floor_labels() -> list[tuple[str, float, float, float, float]]:
        """Ground floor (left) + first floor (right) label anchors."""
        return [
            # Ground floor
            ("PARKING", 0.12, 0.80, 0.10, 0.05),
            ("CAR", 0.13, 0.84, 0.08, 0.04),
            ("LOBBY", 0.22, 0.78, 0.08, 0.04),
            ("GARDEN", 0.34, 0.86, 0.08, 0.04),
            ("LIVING", 0.32, 0.62, 0.10, 0.05),
            ("DINING", 0.22, 0.48, 0.10, 0.04),
            ("KITCHEN", 0.14, 0.22, 0.10, 0.05),
            ("UTILITY", 0.14, 0.12, 0.10, 0.04),
            ("BEDROOM", 0.34, 0.18, 0.12, 0.05),
            ("TOILET", 0.38, 0.30, 0.08, 0.04),
            ("TOILET", 0.26, 0.36, 0.08, 0.04),
            ("WASH", 0.24, 0.40, 0.07, 0.03),
            ("SOFA", 0.30, 0.66, 0.07, 0.03),
            ("BED", 0.34, 0.22, 0.07, 0.03),
            # First floor
            ("LOUNGE", 0.62, 0.68, 0.10, 0.05),
            ("BALCONY", 0.62, 0.86, 0.10, 0.04),
            ("VOID", 0.70, 0.48, 0.08, 0.04),
            ("PASSAGE", 0.72, 0.42, 0.10, 0.04),
            ("BEDROOM", 0.84, 0.20, 0.12, 0.05),
            ("BEDROOM", 0.84, 0.72, 0.12, 0.05),
            ("WALK IN WARDROBE", 0.76, 0.30, 0.12, 0.04),
            ("WALK IN WARDROBE", 0.76, 0.62, 0.12, 0.04),
            ("TOILET", 0.90, 0.28, 0.08, 0.04),
            ("TOILET", 0.90, 0.78, 0.08, 0.04),
            ("STUDY", 0.60, 0.28, 0.08, 0.04),
            ("BED", 0.84, 0.24, 0.07, 0.03),
            ("BED", 0.84, 0.76, 0.07, 0.03),
            ("SOFA", 0.64, 0.72, 0.07, 0.03),
        ]
