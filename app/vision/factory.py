"""Vision factory — wires replaceable detectors from config."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_nested, get_settings, load_yaml_config
from app.vision.base import BaseDetector, BaseOCR, DetectorConfig
from app.vision.detectors.amenities import CarDetector, FurnitureDetector, PoolDetector
from app.vision.detectors.door import DoorDetector
from app.vision.detectors.room import RoomDetector, ViTRoomDetector
from app.vision.detectors.wall import WallDetector
from app.vision.detectors.window import WindowDetector
from app.vision.ocr.mock_ocr import MockOCR
from app.vision.ocr.paddle_ocr import PaddleOCRBackend


@dataclass
class VisionBundle:
    """Independent detectors sharing a common config source."""

    room: BaseDetector
    wall: BaseDetector
    door: BaseDetector
    window: BaseDetector
    car: CarDetector
    pool: PoolDetector
    furniture: FurnitureDetector
    ocr: BaseOCR


class VisionFactory:
    """Create vision components without hardcoding model names."""

    ROOM_REGISTRY: dict[str, type[BaseDetector]] = {
        "heuristic_room_v1": RoomDetector,
        "vit_room_v1": ViTRoomDetector,
    }
    WALL_REGISTRY: dict[str, type[BaseDetector]] = {
        "heuristic_wall_v1": WallDetector,
    }
    DOOR_REGISTRY: dict[str, type[BaseDetector]] = {
        "heuristic_door_v1": DoorDetector,
    }
    WINDOW_REGISTRY: dict[str, type[BaseDetector]] = {
        "heuristic_window_v1": WindowDetector,
    }

    @classmethod
    def create(cls, settings: Settings | None = None) -> VisionBundle:
        settings = settings or get_settings()
        yaml_cfg = load_yaml_config()
        device = settings.device

        room_name = settings.room_detector_model
        wall_name = settings.wall_detector_model
        door_name = settings.door_detector_model
        window_name = settings.window_detector_model

        room_cls = cls.ROOM_REGISTRY.get(room_name, RoomDetector)
        wall_cls = cls.WALL_REGISTRY.get(wall_name, WallDetector)
        door_cls = cls.DOOR_REGISTRY.get(door_name, DoorDetector)
        window_cls = cls.WINDOW_REGISTRY.get(window_name, WindowDetector)

        def thr(section: str, default: float = 0.3) -> float:
            return float(
                get_nested(yaml_cfg, "vision", section, "confidence_threshold", default=default)
            )

        ocr: BaseOCR
        if settings.ocr_backend == "paddleocr":
            ocr = PaddleOCRBackend(model_name=settings.ocr_model)
        else:
            ocr = MockOCR(model_name=settings.ocr_model)

        car_name = getattr(settings, "car_detector_model", "heuristic_car_v1")
        pool_name = getattr(settings, "pool_detector_model", "heuristic_pool_v1")
        furniture_name = getattr(settings, "furniture_detector_model", "heuristic_furniture_v1")

        return VisionBundle(
            room=room_cls(
                DetectorConfig(
                    model_name=room_name,
                    device=device,
                    confidence_threshold=thr("room_detector", 0.35),
                )
            ),
            wall=wall_cls(
                DetectorConfig(
                    model_name=wall_name, device=device, confidence_threshold=thr("wall_detector")
                )
            ),
            door=door_cls(
                DetectorConfig(
                    model_name=door_name, device=device, confidence_threshold=thr("door_detector")
                )
            ),
            window=window_cls(
                DetectorConfig(
                    model_name=window_name,
                    device=device,
                    confidence_threshold=thr("window_detector"),
                )
            ),
            car=CarDetector(
                DetectorConfig(
                    model_name=car_name,
                    device=device,
                    confidence_threshold=thr("car_detector", 0.35),
                )
            ),
            pool=PoolDetector(
                DetectorConfig(
                    model_name=pool_name,
                    device=device,
                    confidence_threshold=thr("pool_detector", 0.35),
                )
            ),
            furniture=FurnitureDetector(
                DetectorConfig(
                    model_name=furniture_name,
                    device=device,
                    confidence_threshold=thr("furniture_detector", 0.35),
                )
            ),
            ocr=ocr,
        )
