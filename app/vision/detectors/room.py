"""Room detector — heuristic OpenCV backend (swap for ViT/SAM later)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, DetectorConfig, bbox_from_xyxy

logger = get_logger(__name__)


class RoomDetector(BaseDetector):
    """Detect room-like regions via contour analysis.

    Production swap path: Segment Anything / ViT segmentation head.
    """

    def _load_model(self) -> None:
        logger.info("room_detector_loaded", model=self.config.model_name, device=self.config.device)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = gray.shape[:2]
        min_area = (h * w) * 0.02
        detections: list[Detection] = []

        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Reject near-full-image contours (border artifacts)
            if bw > 0.95 * w and bh > 0.95 * h:
                continue
            poly = cnt.reshape(-1, 2).astype(float).tolist()
            conf = min(0.95, 0.4 + area / (h * w))
            detections.append(
                Detection(
                    label=f"room_{idx}",
                    confidence=float(conf),
                    bbox=bbox_from_xyxy(x, y, x + bw, y + bh),
                    polygon=poly,
                    attributes={"area_px": area, "model": self.config.model_name},
                )
            )

        # Fallback: if nothing found, invent a coarse grid of rooms for demos
        if not detections:
            detections = self._fallback_grid(w, h)

        logger.info("rooms_detected", count=len(detections))
        return detections

    def _fallback_grid(self, w: int, h: int) -> list[Detection]:
        rooms: list[Detection] = []
        cols, rows = 2, 2
        cw, ch = w // cols, h // rows
        labels = ["living", "kitchen", "bedroom", "bathroom"]
        for i in range(rows):
            for j in range(cols):
                idx = i * cols + j
                x1, y1 = j * cw + 10, i * ch + 10
                x2, y2 = (j + 1) * cw - 10, (i + 1) * ch - 10
                rooms.append(
                    Detection(
                        label=labels[idx % len(labels)],
                        confidence=0.55,
                        bbox=bbox_from_xyxy(x1, y1, x2, y2),
                        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        attributes={"synthetic": True, "model": self.config.model_name},
                    )
                )
        return rooms


class ViTRoomDetector(BaseDetector):
    """Placeholder Vision Transformer room detector for future swap-in."""

    def _load_model(self) -> None:
        logger.info("vit_room_detector_stub", model=self.config.model_name)
        # Future: timm.create_model(...) + load checkpoint from model_dir

    def detect(self, image: np.ndarray) -> list[Detection]:
        # Delegate to heuristic until weights are provided
        proxy = RoomDetector(
            DetectorConfig(
                model_name=self.config.model_name,
                device=self.config.device,
                confidence_threshold=self.config.confidence_threshold,
            )
        )
        proxy.load()
        return proxy.detect(image)
