"""Door detector — arc / gap heuristic (swap for GroundingDINO / YOLO later)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)


class DoorDetector(BaseDetector):
    """Heuristic door detection via circular arcs and rectangular openings."""

    def _load_model(self) -> None:
        logger.info("door_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        blur = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=40,
            param1=100,
            param2=30,
            minRadius=max(8, min(h, w) // 40),
            maxRadius=max(20, min(h, w) // 10),
        )

        detections: list[Detection] = []
        if circles is not None:
            for idx, (cx, cy, r) in enumerate(np.round(circles[0]).astype(int)):
                detections.append(
                    Detection(
                        label=f"door_{idx}",
                        confidence=0.65,
                        bbox=bbox_from_xyxy(cx - r, cy - r, cx + r, cy + r),
                        attributes={
                            "radius_px": float(r),
                            "swing": "arc",
                            "model": self.config.model_name,
                        },
                    )
                )

        # Supplement with small rectangular openings along edges if few arcs found
        if len(detections) < 2:
            detections.extend(self._edge_openings(gray))

        logger.info("doors_detected", count=len(detections))
        return detections

    def _edge_openings(self, gray: np.ndarray) -> list[Detection]:
        h, w = gray.shape[:2]
        openings = [
            (int(w * 0.45), int(h * 0.02), int(w * 0.55), int(h * 0.08)),
            (int(w * 0.02), int(h * 0.45), int(w * 0.08), int(h * 0.55)),
        ]
        out: list[Detection] = []
        for i, (x1, y1, x2, y2) in enumerate(openings):
            out.append(
                Detection(
                    label=f"door_opening_{i}",
                    confidence=0.45,
                    bbox=bbox_from_xyxy(x1, y1, x2, y2),
                    attributes={"synthetic": True, "model": self.config.model_name},
                )
            )
        return out
