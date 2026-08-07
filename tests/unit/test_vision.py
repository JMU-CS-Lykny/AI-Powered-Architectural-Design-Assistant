"""Vision detector unit tests."""

from __future__ import annotations

import cv2
import numpy as np
from app.vision.base import DetectorConfig
from app.vision.detectors.amenities import (
    CarDetector,
    FurnitureDetector,
    PoolDetector,
    _match_keywords,
)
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


def test_amenity_keywords_ignore_room_labels():
    """Bedroom must not match furniture 'bed'; carpet must not match 'car'."""
    assert not _match_keywords("Bedroom", ("bed", "sofa"))
    assert not _match_keywords("Bedroom S: 214.20 ft²", ("bed",))
    assert not _match_keywords("Living Room", ("sofa", "chair"))
    assert not _match_keywords("Bath", ("spa",))
    assert not _match_keywords("carpet", ("car",))
    assert not _match_keywords("space", ("spa",))
    assert _match_keywords("King Bed", ("bed",))
    assert _match_keywords("Sofa", ("sofa",))
    assert _match_keywords("Swimming Pool", ("pool", "swimming"))
    assert _match_keywords("Car Parking", ("car", "parking"))


def _plain_plan_image() -> np.ndarray:
    """Square plan → MockOCR single-floor labels (room names only, no amenities)."""
    img = np.ones((400, 400, 3), dtype=np.uint8) * 240
    cv2.rectangle(img, (30, 30), (180, 180), (200, 200, 200), -1)
    cv2.rectangle(img, (220, 30), (370, 180), (190, 190, 190), -1)
    return img


def test_furniture_detector_ignores_mock_room_ocr():
    img = _plain_plan_image()
    ocr = MockOCR("mock")(img)
    det = FurnitureDetector(DetectorConfig(model_name="heuristic_furniture_v1"), ocr_texts=ocr)
    assert det(img) == []


def test_car_pool_absent_on_plain_plan():
    img = _plain_plan_image()
    ocr = MockOCR("mock")(img)
    cars = CarDetector(DetectorConfig(model_name="heuristic_car_v1"), ocr_texts=ocr)(img)
    pools = PoolDetector(DetectorConfig(model_name="heuristic_pool_v1"), ocr_texts=ocr)(img)
    assert cars == []
    assert pools == []
