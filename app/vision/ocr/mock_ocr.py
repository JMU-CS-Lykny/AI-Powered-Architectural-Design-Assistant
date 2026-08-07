"""Mock OCR for CI / offline demos — layout-profile aware labels."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.logging import get_logger
from app.vision.base import BaseOCR
from app.vision.layout_profile import looks_like_dual_sheets

logger = get_logger(__name__)


class MockOCR(BaseOCR):
    """Emit room/amenity labels matched to the kind of floor-plan image.

    Profiles:
    - dual_bw: side-by-side ground/first CAD sheets
    - furnished_color: single-level colored plans (e.g. Cedreo barndo)
    - single_bw: simple single-sheet plans
    """

    def _load_model(self) -> None:
        logger.info("mock_ocr_loaded", model=self.model_name)

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        profile = self._detect_profile(bgr, gray)
        if profile == "dual_bw":
            specs = self._dual_floor_labels()
        elif profile == "furnished_color":
            specs = self._furnished_single_labels()
        else:
            specs = self._single_floor_labels()

        results: list[dict[str, Any]] = []
        for text, fx, fy, tw, th in specs:
            cx, cy = w * fx, h * fy
            bw, bh = w * tw, h * th
            results.append(
                {
                    "text": text,
                    "confidence": 0.88,
                    "bbox": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                    "model": self.model_name,
                }
            )
        logger.info(
            "ocr_results",
            count=len(results),
            backend="mock",
            profile=profile,
        )
        return results

    def _detect_profile(self, bgr: np.ndarray, gray: np.ndarray) -> str:
        # Strict dual-sheet check (avoids open living rooms as false gutters).
        if looks_like_dual_sheets(gray):
            return "dual_bw"
        h, w = gray.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        sat_hi = float(np.percentile(sat, 92))
        colorful = sat_hi >= 45 or float(np.mean(sat > 28)) > 0.01
        # Wide marketing plans are often grayscale WebP but still furnished.
        if colorful or w >= h * 1.35:
            return "furnished_color"
        return "single_bw"

    @staticmethod
    def _single_floor_labels() -> list[tuple[str, float, float, float, float]]:
        return [
            ("Living Room", 0.28, 0.30, 0.16, 0.06),
            ("Kitchen", 0.70, 0.28, 0.14, 0.06),
            ("Bedroom", 0.28, 0.70, 0.14, 0.06),
            ("Bath", 0.70, 0.70, 0.12, 0.06),
        ]

    @staticmethod
    def _furnished_single_labels() -> list[tuple[str, float, float, float, float]]:
        """Cedreo-style single-level furnished plan (barndo / villa)."""
        return [
            ("Bedroom", 0.18, 0.72, 0.14, 0.05),
            ("Dressing room", 0.16, 0.42, 0.14, 0.05),
            ("Bathroom", 0.18, 0.18, 0.12, 0.05),
            ("Laundry room", 0.38, 0.16, 0.12, 0.05),
            ("Toilet", 0.42, 0.42, 0.08, 0.04),
            ("Living room", 0.55, 0.32, 0.14, 0.05),
            ("Dining room", 0.48, 0.72, 0.12, 0.05),
            ("Kitchen", 0.68, 0.72, 0.12, 0.05),
            ("Porch", 0.88, 0.48, 0.10, 0.05),
            ("Under stairs", 0.72, 0.18, 0.12, 0.04),
            ("Sofa", 0.58, 0.38, 0.07, 0.03),
            ("Bed", 0.18, 0.78, 0.07, 0.03),
            ("DOOR", 0.28, 0.55, 0.05, 0.03),
            ("DOOR", 0.36, 0.30, 0.05, 0.03),
            ("DOOR", 0.48, 0.28, 0.05, 0.03),
            ("DOOR", 0.78, 0.42, 0.05, 0.03),
        ]

    @staticmethod
    def _dual_floor_labels() -> list[tuple[str, float, float, float, float]]:
        """Ground floor (left) + first floor (right) label anchors."""
        return [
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
            ("PORCH", 0.18, 0.90, 0.08, 0.03),
            ("SOFA", 0.30, 0.66, 0.07, 0.03),
            ("BED", 0.34, 0.22, 0.07, 0.03),
            ("DOOR", 0.28, 0.55, 0.05, 0.03),
            ("DOOR", 0.22, 0.40, 0.05, 0.03),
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
            ("DOOR", 0.78, 0.55, 0.05, 0.03),
        ]
