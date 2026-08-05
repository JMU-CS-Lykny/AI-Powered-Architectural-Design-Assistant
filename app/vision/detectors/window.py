"""Window detector — parallel line / facade heuristic."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)


class WindowDetector(BaseDetector):
    """Detect window-like rectangles on the building perimeter."""

    def _load_model(self) -> None:
        logger.info("window_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        edges = cv2.Canny(gray, 50, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < (h * w) * 0.0015 or area > (h * w) * 0.03:
                continue
            aspect = bw / max(bh, 1)
            if not (1.8 <= aspect <= 8.0 or 1.8 <= (1 / max(aspect, 1e-6)) <= 8.0):
                continue
            # Windows sit on the exterior shell — ignore deep-interior furniture
            near_border = x < w * 0.08 or x + bw > w * 0.92 or y < h * 0.08 or y + bh > h * 0.92
            if not near_border:
                continue
            # Prefer thin wall-slot shapes over chunky furniture boxes
            thin = min(bw, bh) <= max(12, min(h, w) * 0.045)
            if not thin and min(bw, bh) > max(bw, bh) * 0.55:
                continue
            detections.append(
                Detection(
                    label=f"window_{len(detections)}",
                    confidence=0.58 if thin else 0.5,
                    bbox=bbox_from_xyxy(x, y, x + bw, y + bh),
                    attributes={"aspect": float(aspect), "model": self.config.model_name},
                )
            )

        detections = self._nms(detections, iou_thresh=0.35)
        detections = [
            Detection(
                label=f"window_{i}",
                confidence=d.confidence,
                bbox=d.bbox,
                polygon=d.polygon,
                attributes=d.attributes,
            )
            for i, d in enumerate(detections[:8])
        ]

        if not detections:
            detections = self._synthetic_windows(w, h)

        logger.info("windows_detected", count=len(detections))
        return detections

    def _nms(self, detections: list[Detection], iou_thresh: float) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            if any(self._iou(det, k) > iou_thresh for k in kept):
                continue
            kept.append(det)
        return kept

    @staticmethod
    def _iou(a: Detection, b: Detection) -> float:
        ax1, ay1 = a.bbox.x1, a.bbox.y1
        ax2, ay2 = a.bbox.x2, a.bbox.y2
        bx1, by1 = b.bbox.x1, b.bbox.y1
        bx2, by2 = b.bbox.x2, b.bbox.y2
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = a.bbox.width * a.bbox.height + b.bbox.width * b.bbox.height - inter
        return float(inter / max(union, 1e-6))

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
