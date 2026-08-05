"""Room detector — heuristic OpenCV backend (swap for ViT/SAM later)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.vision.base import BaseDetector, DetectorConfig, bbox_from_xyxy

logger = get_logger(__name__)


class RoomDetector(BaseDetector):
    """Detect room-like regions via floor-plan space segmentation.

    Handles side-by-side dual floor plans (ground + first) by splitting
    on a vertical gutter and detecting each half independently.
    """

    def _load_model(self) -> None:
        logger.info("room_detector_loaded", model=self.config.model_name, device=self.config.device)

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]

        split = self._find_dual_plan_split(gray)
        if split is not None:
            left = self._detect_single(gray[:, :split], x_offset=0, floor="ground")
            right = self._detect_single(gray[:, split:], x_offset=split, floor="first")
            detections = left + right
            if len(detections) >= 4:
                logger.info("rooms_detected", count=len(detections), mode="dual_plan", split=split)
                return detections

        detections = self._detect_single(gray, x_offset=0, floor="")
        if len(detections) < 2:
            detections = self._external_components(gray) or detections
        if not detections:
            detections = self._fallback_grid(w, h)
        logger.info("rooms_detected", count=len(detections), mode="single")
        return detections

    def _find_dual_plan_split(self, gray: np.ndarray) -> int | None:
        """Find a vertical white gutter between two floor-plan sheets."""
        h, w = gray.shape[:2]
        if w < h * 1.15:
            return None
        # Column ink density (walls are dark)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        col = np.mean(bw > 0, axis=0)
        lo, hi = int(w * 0.35), int(w * 0.65)
        band = col[lo:hi]
        if band.size == 0:
            return None
        # Prefer lowest-ink column near center
        idx = int(np.argmin(band)) + lo
        if float(col[idx]) > 0.12:
            return None
        # Require both sides to still contain ink (real plan content)
        left_ink = float(np.mean(col[: idx - 4])) if idx > 8 else 0.0
        right_ink = float(np.mean(col[idx + 4 :])) if idx < w - 8 else 0.0
        if left_ink < 0.04 or right_ink < 0.04:
            return None
        return idx

    def _detect_single(
        self, gray: np.ndarray, x_offset: int = 0, floor: str = ""
    ) -> list[Detection]:
        detections = self._segment_interior_rooms(gray, x_offset=x_offset, floor=floor)
        if len(detections) < 2:
            alt = self._external_components(gray, x_offset=x_offset, floor=floor)
            if len(alt) > len(detections):
                detections = alt
        return detections

    def _segment_interior_rooms(
        self, gray: np.ndarray, x_offset: int = 0, floor: str = ""
    ) -> list[Detection]:
        """Segment rooms by thickening walls (seal door gaps) then flood exterior."""
        h, w = gray.shape[:2]
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, walls = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if float(np.mean(walls)) > 127:
            walls = cv2.bitwise_not(walls)

        seal = max(3, min(h, w) // 70)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (seal, seal))
        walls_thick = cv2.dilate(walls, kernel, iterations=1)

        interior = cv2.bitwise_not(walls_thick)
        flood = interior.copy()
        mask = np.zeros((h + 2, w + 2), np.uint8)
        for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2)):
            x, y = seed
            if 0 <= x < w and 0 <= y < h and flood[y, x] == 255:
                cv2.floodFill(flood, mask, seed, 0)

        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        flood = cv2.morphologyEx(flood, cv2.MORPH_OPEN, open_k, iterations=1)

        # Distance-transform peaks → markers help separate rooms touching at doors
        dist = cv2.distanceTransform(flood, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.28 * dist.max() if dist.max() > 0 else 0, 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(flood, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        color = cv2.cvtColor(flood, cv2.COLOR_GRAY2BGR)
        try:
            cv2.watershed(color, markers)
            labeled = np.uint8(markers > 1) * 255
            # Rebuild per-marker masks for cleaner polygons
            detections = self._detections_from_markers(
                markers, h, w, x_offset=x_offset, floor=floor
            )
            if len(detections) >= 3:
                return detections
        except Exception:  # noqa: BLE001
            labeled = flood

        return self._detections_from_mask(labeled if labeled is not None else flood, h, w, x_offset, floor)

    def _detections_from_markers(
        self,
        markers: np.ndarray,
        h: int,
        w: int,
        x_offset: int,
        floor: str,
    ) -> list[Detection]:
        min_area = (h * w) * 0.010
        max_area = (h * w) * 0.62
        detections: list[Detection] = []
        for label in np.unique(markers):
            if label <= 1:
                continue
            mask = np.uint8(markers == label) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0.92 * w and bh > 0.92 * h:
                continue
            fill = area / max(bw * bh, 1)
            if fill < 0.18:
                continue
            poly = [[float(p[0] + x_offset), float(p[1])] for p in cnt.reshape(-1, 2)]
            conf = min(0.95, 0.45 + area / (h * w))
            rid = len(detections)
            detections.append(
                Detection(
                    label=f"room_{floor}_{rid}" if floor else f"room_{rid}",
                    confidence=float(conf),
                    bbox=bbox_from_xyxy(x + x_offset, y, x + bw + x_offset, y + bh),
                    polygon=poly,
                    attributes={
                        "area_px": area,
                        "model": self.config.model_name,
                        "floor": floor or "main",
                    },
                )
            )
            if len(detections) >= 20:
                break
        return detections

    def _detections_from_mask(
        self,
        mask: np.ndarray,
        h: int,
        w: int,
        x_offset: int,
        floor: str,
    ) -> list[Detection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (h * w) * 0.010
        max_area = (h * w) * 0.62
        detections: list[Detection] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0.92 * w and bh > 0.92 * h:
                continue
            fill = area / max(bw * bh, 1)
            if fill < 0.18:
                continue
            poly = [[float(p[0] + x_offset), float(p[1])] for p in cnt.reshape(-1, 2)]
            rid = len(detections)
            detections.append(
                Detection(
                    label=f"room_{floor}_{rid}" if floor else f"room_{rid}",
                    confidence=min(0.95, 0.45 + area / (h * w)),
                    bbox=bbox_from_xyxy(x + x_offset, y, x + bw + x_offset, y + bh),
                    polygon=poly,
                    attributes={
                        "area_px": area,
                        "model": self.config.model_name,
                        "floor": floor or "main",
                    },
                )
            )
            if len(detections) >= 20:
                break
        return detections

    def _external_components(
        self, gray: np.ndarray, x_offset: int = 0, floor: str = ""
    ) -> list[Detection]:
        h, w = gray.shape[:2]
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (h * w) * 0.015
        detections: list[Detection] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw > 0.95 * w and bh > 0.95 * h:
                continue
            poly = [[float(p[0] + x_offset), float(p[1])] for p in cnt.reshape(-1, 2)]
            rid = len(detections)
            detections.append(
                Detection(
                    label=f"room_{floor}_{rid}" if floor else f"room_{rid}",
                    confidence=min(0.9, 0.4 + area / (h * w)),
                    bbox=bbox_from_xyxy(x + x_offset, y, x + bw + x_offset, y + bh),
                    polygon=poly,
                    attributes={
                        "area_px": area,
                        "model": self.config.model_name,
                        "legacy": True,
                        "floor": floor or "main",
                    },
                )
            )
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

    def detect(self, image: np.ndarray) -> list[Detection]:
        proxy = RoomDetector(
            DetectorConfig(
                model_name=self.config.model_name,
                device=self.config.device,
                confidence_threshold=self.config.confidence_threshold,
            )
        )
        proxy.load()
        return proxy.detect(image)
