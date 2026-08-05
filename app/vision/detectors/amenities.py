"""Amenity detectors: car, swimming pool, furniture.

Only report detections when there is clear evidence (OCR keyword and/or
strong visual cue). Never invent amenities on plain floor plans.
"""

from __future__ import annotations

import re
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

# Room / area labels that must never become amenity detections.
ROOM_LABEL_BLOCKLIST = (
    "bedroom",
    "bathroom",
    "bath",
    "living",
    "kitchen",
    "dining",
    "laundry",
    "toilet",
    "porch",
    "hallway",
    "corridor",
    "closet",
    "dressing",
    "garage",  # garage is a room type; car detector still matches "garage" as parking
    "room",
    "master",
    "suite",
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_room_label(text: str) -> bool:
    """True when OCR text is a room/area name, not an amenity object label."""
    lower = _normalize_text(text)
    if not lower:
        return False
    # Strip area annotations: "Bedroom S: 214.20 ft²"
    core = re.split(r"[:|/]|ft|\d", lower, maxsplit=1)[0].strip(" .-_")
    tokens = re.findall(r"[a-z]+", core)
    if not tokens:
        return False
    # Exact room words, or "<room> room"
    if not any(t in ROOM_LABEL_BLOCKLIST for t in tokens):
        return False
    # Allow explicit amenity phrases like "car parking" even if mixed later
    amenity_tokens = set(CAR_KEYWORDS + POOL_KEYWORDS + FURNITURE_KEYWORDS) - {"garage"}
    hard_rooms = ("bedroom", "bathroom", "living", "kitchen", "dining")
    has_amenity = any(t in amenity_tokens for t in tokens)
    has_hard_room = any(t in hard_rooms for t in tokens)
    return not (has_amenity and not has_hard_room)


def _match_keywords(text: str, keywords: tuple[str, ...]) -> bool:
    """Whole-word keyword match — avoids 'bed' in 'Bedroom', 'car' in 'carpet'."""
    if _is_room_label(text):
        return False
    lower = _normalize_text(text)
    for keyword in keywords:
        # Word boundary; allow plurals (beds, chairs, pools)
        pattern = rf"\b{re.escape(keyword)}s?\b"
        if re.search(pattern, lower):
            return True
    return False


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
    """Detect cars from OCR keywords and/or parking-bay vehicle shapes."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("car_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        detections = _ocr_detections(self.ocr_texts, CAR_KEYWORDS, "car", pad=28)
        # Parking OCR often says PARKING — expand bbox to a car footprint
        for det in list(detections):
            text = str((det.attributes or {}).get("ocr_text", "")).lower()
            if "parking" in text or "garage" in text:
                bw = max(det.bbox.width, 36)
                bh = max(det.bbox.height, 22)
                detections.append(
                    Detection(
                        label="car_parking",
                        confidence=max(det.confidence, 0.72),
                        bbox=bbox_from_xyxy(
                            det.bbox.cx - bw * 0.9,
                            det.bbox.cy - bh * 0.2,
                            det.bbox.cx + bw * 0.9,
                            det.bbox.cy + bh * 1.6,
                        ),
                        attributes={"source": "ocr_parking", "ocr_text": text},
                    )
                )
        detections.extend(self._visual_detect(image))
        detections = _nms_by_center(detections, min_dist=36)
        logger.info("cars_detected", count=len(detections))
        return detections

    def _visual_detect(self, image: np.ndarray) -> list[Detection]:
        """Find compact mid-tone blobs typical of plan-drawn cars in parking bays."""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # Focus lower-left (typical ground-floor parking) + full scan fallback
        rois = [(0, int(h * 0.45), int(w * 0.55), h), (0, 0, w, h)]
        out: list[Detection] = []
        for x0, y0, x1, y1 in rois:
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            blur = cv2.GaussianBlur(patch, (5, 5), 0)
            edges = cv2.Canny(blur, 40, 120)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_a = (h * w) * 0.004
            max_a = (h * w) * 0.06
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_a or area > max_a:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / max(bh, 1)
                if not (1.4 <= aspect <= 3.2):
                    continue
                fill = area / max(bw * bh, 1)
                if fill < 0.25 or fill > 0.85:
                    continue
                # Prefer mid-tone car body (not solid black walls)
                roi = patch[y : y + bh, x : x + bw]
                mean = float(np.mean(roi)) if roi.size else 0
                if mean < 90 or mean > 230:
                    continue
                out.append(
                    Detection(
                        label=f"car_vis_{len(out)}",
                        confidence=0.66,
                        bbox=bbox_from_xyxy(x0 + x, y0 + y, x0 + x + bw, y0 + y + bh),
                        attributes={"source": "visual", "aspect": float(aspect)},
                    )
                )
                if len(out) >= 2:
                    return out
        return out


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
    """Detect furniture from OCR labels and simple bed/sofa shape cues."""

    def __init__(self, config, ocr_texts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(config)
        self.ocr_texts = ocr_texts or []

    def set_ocr_texts(self, ocr_texts: list[dict[str, Any]]) -> None:
        self.ocr_texts = ocr_texts

    def _load_model(self) -> None:
        logger.info("furniture_detector_loaded", model=self.config.model_name)

    def detect(self, image: np.ndarray) -> list[Detection]:
        detections = _ocr_detections(self.ocr_texts, FURNITURE_KEYWORDS, "furniture", pad=22)
        detections.extend(self._visual_beds(image))
        detections = _nms_by_center(detections, min_dist=28)
        logger.info("furniture_detected", count=len(detections))
        return detections

    def _visual_beds(self, image: np.ndarray) -> list[Detection]:
        """Detect double-bed rectangles common in furnished CAD plans."""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 50, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection] = []
        min_a = (h * w) * 0.0025
        max_a = (h * w) * 0.035
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_a or area > max_a:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if not (1.35 <= aspect <= 2.4):
                continue
            fill = area / max(bw * bh, 1)
            if fill < 0.35:
                continue
            if x < w * 0.02 or y < h * 0.02 or x + bw > w * 0.98 or y + bh > h * 0.98:
                continue
            out.append(
                Detection(
                    label=f"furniture_bed_{len(out)}",
                    confidence=0.58,
                    bbox=bbox_from_xyxy(x, y, x + bw, y + bh),
                    attributes={"source": "visual_bed", "kind": "bed"},
                )
            )
            if len(out) >= 6:
                break
        return out
