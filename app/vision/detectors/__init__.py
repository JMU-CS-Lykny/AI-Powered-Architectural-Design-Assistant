"""Independent detector implementations."""

from app.vision.detectors.amenities import CarDetector, FurnitureDetector, PoolDetector
from app.vision.detectors.door import DoorDetector
from app.vision.detectors.room import RoomDetector
from app.vision.detectors.wall import WallDetector
from app.vision.detectors.window import WindowDetector

__all__ = [
    "RoomDetector",
    "WallDetector",
    "DoorDetector",
    "WindowDetector",
    "CarDetector",
    "PoolDetector",
    "FurnitureDetector",
]
