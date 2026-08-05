"""Wall detector — line / Hough based heuristic (swap for YOLO/SAM later)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)


class WallDetector(BaseDetector):
    """Detect wall segments via Canny + Probabilistic Hough Transform."""

    def _load_model(self) -> None:
        logger.info("wall_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        min_len = max(24, min(gray.shape[:2]) // 8)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=90,
            minLineLength=min_len,
            maxLineGap=16,
        )

        detections: list[Detection] = []
        if lines is None:
            logger.info("walls_detected", count=0)
            return detections

        # Prefer longer structural walls; drop short dimension ticks / furniture edges
        candidates: list[tuple[float, float, float, float, float]] = []
        for line in lines:
            x1, y1, x2, y2 = map(float, np.asarray(line).reshape(-1)[:4])
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length < min_len:
                continue
            candidates.append((length, x1, y1, x2, y2))

        candidates.sort(reverse=True)
        for idx, (length, x1, y1, x2, y2) in enumerate(candidates[:24]):
            pad = 4.0
            detections.append(
                Detection(
                    label=f"wall_{idx}",
                    confidence=min(0.9, 0.35 + length / (sum(gray.shape[:2]))),
                    bbox=bbox_from_xyxy(
                        min(x1, x2) - pad,
                        min(y1, y2) - pad,
                        max(x1, x2) + pad,
                        max(y1, y2) + pad,
                    ),
                    polygon=[[x1, y1], [x2, y2]],
                    attributes={
                        "length_px": length,
                        "orientation": "horizontal" if abs(y2 - y1) < abs(x2 - x1) else "vertical",
                        "model": self.config.model_name,
                    },
                )
            )

        logger.info("walls_detected", count=len(detections))
        return detections
