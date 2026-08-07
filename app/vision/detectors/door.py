"""Door detector — swing arcs + OCR 'DOOR' labels (no fake edge openings)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)

DOOR_OCR_KEYWORDS = ("door", "entrance", "portal")


class DoorDetector(BaseDetector):
    """Detect doors from swing arcs and OCR labels — never invent openings."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("door_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        ocr_doors = self._ocr_doors()
        arc_doors = self._arc_doors(gray)
        # Prefer OCR doors; only top-scoring arcs that clear NMS (cuts false swings)
        detections = list(ocr_doors)
        arc_budget = 2 if ocr_doors else 4
        for arc in arc_doors:
            if any(
                abs(arc.bbox.cx - d.bbox.cx) < 40 and abs(arc.bbox.cy - d.bbox.cy) < 40
                for d in detections
            ):
                continue
            detections.append(arc)
            if (
                sum(1 for d in detections if (d.attributes or {}).get("source") == "hough")
                >= arc_budget
            ):
                break
        detections = self._nms(detections, min_dist=34)
        logger.info(
            "doors_detected",
            count=len(detections),
            ocr=len(ocr_doors),
            arcs=len(arc_doors),
        )
        return detections

    def _ocr_doors(self) -> list[Detection]:
        out: list[Detection] = []
        for i, item in enumerate(self.ocr_texts):
            text = str(item.get("text", "")).strip().lower()
            if not text:
                continue
            if not any(k in text for k in DOOR_OCR_KEYWORDS):
                continue
            # Avoid matching "outdoor" alone without door
            if "outdoor" in text and "door" not in text:
                continue
            bbox = item.get("bbox") or [0, 0, 0, 0]
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = map(float, bbox[:4])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            pad = 14.0
            out.append(
                Detection(
                    label=f"door_ocr_{i}",
                    confidence=float(item.get("confidence", 0.75)),
                    bbox=bbox_from_xyxy(cx - pad, cy - pad, cx + pad, cy + pad),
                    attributes={"source": "ocr", "ocr_text": item.get("text")},
                )
            )
        return out

    def _arc_doors(self, gray: np.ndarray) -> list[Detection]:
        h, w = gray.shape[:2]
        blur = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.3,
            minDist=max(40, min(h, w) // 12),
            param1=130,
            param2=42,
            minRadius=max(10, min(h, w) // 48),
            maxRadius=max(18, min(h, w) // 16),
        )
        wall_mask = self._wall_proximity_mask(gray)
        detections: list[Detection] = []
        if circles is None:
            return detections
        for idx, (cx, cy, r) in enumerate(np.round(circles[0]).astype(int)):
            if not self._looks_like_door_swing(gray, wall_mask, int(cx), int(cy), int(r)):
                continue
            detections.append(
                Detection(
                    label=f"door_{idx}",
                    confidence=0.7,
                    bbox=bbox_from_xyxy(cx - r, cy - r, cx + r, cy + r),
                    attributes={
                        "radius_px": float(r),
                        "swing": "arc",
                        "source": "hough",
                        "model": self.config.model_name,
                    },
                )
            )
            if len(detections) >= 12:
                break
        return detections

    def _wall_proximity_mask(self, gray: np.ndarray) -> np.ndarray:
        edges = cv2.Canny(gray, 50, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        return cv2.dilate(edges, kernel, iterations=2)

    def _looks_like_door_swing(
        self,
        gray: np.ndarray,
        wall_mask: np.ndarray,
        cx: int,
        cy: int,
        r: int,
    ) -> bool:
        h, w = gray.shape[:2]
        if cx - r < 2 or cy - r < 2 or cx + r >= w - 2 or cy + r >= h - 2:
            return False

        ring = np.zeros_like(gray)
        cv2.circle(ring, (cx, cy), r, 255, 2)
        near_wall = cv2.bitwise_and(wall_mask, ring)
        wall_hits = int(np.count_nonzero(near_wall))
        if wall_hits < max(10, r // 2):
            return False

        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        disk = xx * xx + yy * yy <= (r * 0.65) ** 2
        y1, y2 = max(0, cy - r), min(h, cy + r + 1)
        x1, x2 = max(0, cx - r), min(w, cx + r + 1)
        patch = gray[y1:y2, x1:x2]
        disk = disk[: patch.shape[0], : patch.shape[1]]
        if patch.size == 0 or not np.any(disk):
            return False
        mean_inside = float(np.mean(patch[disk]))
        # Allow light floors and mid-gray furnished plans; reject solid dark fixtures
        return mean_inside >= 140

    @staticmethod
    def _nms(detections: list[Detection], min_dist: float) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            if any(
                abs(det.bbox.cx - k.bbox.cx) < min_dist and abs(det.bbox.cy - k.bbox.cy) < min_dist
                for k in kept
            ):
                continue
            kept.append(det)
        return kept
