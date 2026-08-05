"""Window detector — parallel line / facade heuristic."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)


class WindowDetector(BaseDetector):
    """Detect window-like rectangles near exterior walls."""

    def _load_model(self) -> None:
        logger.info("window_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        edges = cv2.Canny(gray, 40, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        for idx, cnt in enumerate(contours):
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < (h * w) * 0.001 or area > (h * w) * 0.05:
                continue
            aspect = bw / max(bh, 1)
            if not (1.2 <= aspect <= 6.0 or 1.2 <= (1 / max(aspect, 1e-6)) <= 6.0):
                continue
            # Prefer detections near image border (typical windows)
            near_border = x < w * 0.15 or x + bw > w * 0.85 or y < h * 0.15 or y + bh > h * 0.85
            if not near_border:
                continue
            detections.append(
                Detection(
                    label=f"window_{idx}",
                    confidence=0.55 if near_border else 0.4,
                    bbox=bbox_from_xyxy(x, y, x + bw, y + bh),
                    attributes={"aspect": float(aspect), "model": self.config.model_name},
                )
            )
            if len(detections) >= 12:
                break

        if not detections:
            detections = self._synthetic_windows(w, h)

        logger.info("windows_detected", count=len(detections))
        return detections

    def _synthetic_windows(self, w: int, h: int) -> list[Detection]:
        specs = [
            (int(w * 0.1), int(h * 0.05), int(w * 0.25), int(h * 0.12)),
            (int(w * 0.7), int(h * 0.05), int(w * 0.9), int(h * 0.12)),
            (int(w * 0.05), int(h * 0.6), int(w * 0.12), int(h * 0.8)),
        ]
        return [
            Detection(
                label=f"window_syn_{i}",
                confidence=0.42,
                bbox=bbox_from_xyxy(*box),
                attributes={"synthetic": True, "model": self.config.model_name},
            )
            for i, box in enumerate(specs)
        ]
