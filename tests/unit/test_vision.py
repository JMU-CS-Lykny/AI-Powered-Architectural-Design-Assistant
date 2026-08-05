"""Vision detector unit tests."""

from __future__ import annotations

import cv2
import numpy as np

from app.vision.base import DetectorConfig
from app.vision.detectors.door import DoorDetector
from app.vision.detectors.room import RoomDetector
from app.vision.detectors.wall import WallDetector
from app.vision.detectors.window import WindowDetector
from app.vision.factory import VisionFactory
from app.vision.ocr.mock_ocr import MockOCR


def _image() -> np.ndarray:
    img = np.ones((300, 400, 3), dtype=np.uint8) * 240
    cv2.rectangle(img, (20, 20), (180, 140), (200, 200, 200), -1)
    cv2.rectangle(img, (200, 20), (380, 140), (190, 190, 190), -1)
    return img


def test_room_detector_returns_detections():
    det = RoomDetector(DetectorConfig(model_name="heuristic_room_v1"))
    rooms = det(_image())
    assert len(rooms) >= 1
    assert rooms[0].bbox.width > 0


def test_wall_door_window_independent():
    img = _image()
    walls = WallDetector(DetectorConfig(model_name="heuristic_wall_v1"))(img)
    doors = DoorDetector(DetectorConfig(model_name="heuristic_door_v1"))(img)
    windows = WindowDetector(DetectorConfig(model_name="heuristic_window_v1"))(img)
    assert isinstance(walls, list)
    assert isinstance(doors, list)
    assert isinstance(windows, list)


def test_mock_ocr():
    texts = MockOCR("mock")(_image())
    assert len(texts) >= 1
    assert "text" in texts[0]


def test_vision_factory_bundle():
    bundle = VisionFactory.create()
    assert bundle.room is not None
    assert bundle.ocr is not None