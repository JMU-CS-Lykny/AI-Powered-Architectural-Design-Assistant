"""Domain / ML model registries (re-exports for discoverability)."""

from app.graph.models.factory import build_gnn
from app.vision.factory import VisionFactory

__all__ = ["VisionFactory", "build_gnn"]
