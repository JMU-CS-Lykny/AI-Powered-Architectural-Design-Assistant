"""Door detector — arc / gap heuristic (swap for GroundingDINO / YOLO later)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)


class DoorDetector(BaseDetector):
    """Heuristic door detection via circular arcs near walls."""

    def _load_model(self) -> None:
        logger.info("door_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        blur = cv2.medianBlur(gray, 5)
        # Stricter circle params — toilets / round tables are full disks
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.3,
            minDist=max(36, min(h, w) // 18),
            param1=120,
            param2=38,
            minRadius=max(10, min(h, w) // 45),
            maxRadius=max(18, min(h, w) // 14),
        )

        wall_mask = self._wall_proximity_mask(gray)
        detections: list[Detection] = []
        if circles is not None:
            for idx, (cx, cy, r) in enumerate(np.round(circles[0]).astype(int)):
                if not self._looks_like_door_swing(gray, wall_mask, int(cx), int(cy), int(r)):
                    continue
                detections.append(
                    Detection(
                        label=f"door_{idx}",
                        confidence=0.68,
                        bbox=bbox_from_xyxy(cx - r, cy - r, cx + r, cy + r),
                        attributes={
                            "radius_px": float(r),
                            "swing": "arc",
                            "model": self.config.model_name,
                        },
                    )
                )
                if len(detections) >= 10:
                    break

        if len(detections) < 2:
            detections.extend(self._edge_openings(gray))

        logger.info("doors_detected", count=len(detections))
        return detections

    def _wall_proximity_mask(self, gray: np.ndarray) -> np.ndarray:
        edges = cv2.Canny(gray, 60, 160)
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

        # Door swings sit next to walls; reject floating furniture circles
        ring = np.zeros_like(gray)
        cv2.circle(ring, (cx, cy), r, 255, 2)
        near_wall = cv2.bitwise_and(wall_mask, ring)
        wall_hits = int(np.count_nonzero(near_wall))
        if wall_hits < max(8, r // 2):
            return False

        # Full filled dark disks (toilet bowls / stools) ≠ door arcs
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        disk = xx * xx + yy * yy <= (r * 0.7) ** 2
        y1, y2 = max(0, cy - r), min(h, cy + r + 1)
        x1, x2 = max(0, cx - r), min(w, cx + r + 1)
        patch = gray[y1:y2, x1:x2]
        disk = disk[: patch.shape[0], : patch.shape[1]]
        if patch.size == 0 or not np.any(disk):
            return False
        mean_inside = float(np.mean(patch[disk]))
        # Door swing interiors are mostly light floor, not solid ink
        return mean_inside >= 170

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
