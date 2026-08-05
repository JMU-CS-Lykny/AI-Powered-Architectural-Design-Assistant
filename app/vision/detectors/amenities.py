"""Amenity detectors: car, swimming pool, furniture.

Only report detections when there is clear evidence (OCR keyword and/or
strong visual cue). Never invent amenities on plain floor plans.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, bbox_from_xyxy

logger = get_logger(__name__)

CAR_KEYWORDS = ("car", "parking", "garage", "vehicle", "driveway", "automobile")
POOL_KEYWORDS = ("pool", "swimming", "swim", "spa", "jacuzzi")
FURNITURE_KEYWORDS = (
    "sofa",
    "couch",
    "bed",
    "table",
    "desk",
    "chair",
    "furniture",
    "wardrobe",
    "cabinet",
    "tv",
)


def _match_keywords(text: str, keywords: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(k in lower for k in keywords)


def _ocr_detections(
    ocr_texts: list[dict[str, Any]],
    keywords: tuple[str, ...],
    label_prefix: str,
    pad: float = 18.0,
) -> list[Detection]:
    out: list[Detection] = []
    for i, item in enumerate(ocr_texts):
        text = str(item.get("text", ""))
        if not _match_keywords(text, keywords):
            continue
        bbox = item.get("bbox") or [0, 0, 0, 0]
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = map(float, bbox[:4])
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w = max(x2 - x1, pad * 2)
        h = max(y2 - y1, pad * 1.5)
        out.append(
            Detection(
                label=f"{label_prefix}_{text.strip() or i}",
                confidence=float(item.get("confidence", 0.7)),
                bbox=bbox_from_xyxy(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                attributes={"source": "ocr", "ocr_text": text},
            )
        )
    return out


def _nms_by_center(detections: list[Detection], min_dist: float) -> list[Detection]:
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if any(
            abs(det.bbox.cx - k.bbox.cx) < min_dist and abs(det.bbox.cy - k.bbox.cy) < min_dist
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


class CarDetector(BaseDetector):
    """Detect cars only from OCR keywords (no speculative shape guesses)."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("car_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        # OCR-only: gray plan blobs look like cars too often
        detections = _ocr_detections(self.ocr_texts, CAR_KEYWORDS, "car", pad=28)
        detections = _nms_by_center(detections, min_dist=40)
        logger.info("cars_detected", count=len(detections))
        return detections


class PoolDetector(BaseDetector):
    """Detect pools from OCR or a clearly saturated blue filled region."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("pool_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        detections = _ocr_detections(self.ocr_texts, POOL_KEYWORDS, "pool", pad=40)
        detections.extend(self._color_detect(image))
        detections = _nms_by_center(detections, min_dist=50)
        logger.info("pools_detected", count=len(detections))
        return detections

    def _color_detect(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Require vivid turquoise/cyan — skip pale blue UI/backgrounds
        mask = cv2.inRange(hsv, (85, 70, 90), (115, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection] = []
        min_area = (h * w) * 0.015  # at least ~1.5% of image
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > (h * w) * 0.30:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            fill = area / max(bw * bh, 1)
            if fill < 0.55:
                continue
            poly = cnt.reshape(-1, 2).astype(float).tolist()
            out.append(
                Detection(
                    label=f"pool_{idx}",
                    confidence=min(0.92, 0.55 + fill * 0.35),
                    bbox=bbox_from_xyxy(x, y, x + bw, y + bh),
                    polygon=poly,
                    attributes={"source": "color", "fill_ratio": float(fill)},
                )
            )
            if len(out) >= 2:
                break
        return out


class FurnitureDetector(BaseDetector):
    """Detect furniture only when OCR labels mention furniture items."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("furniture_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        # OCR-only — interior shape heuristics invent furniture on empty plans
        detections = _ocr_detections(self.ocr_texts, FURNITURE_KEYWORDS, "furniture", pad=22)
        detections = _nms_by_center(detections, min_dist=28)
        logger.info("furniture_detected", count=len(detections))
        return detections
