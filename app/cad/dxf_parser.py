"""Parse DXF files into architectural entities and scene graphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezdxf
from ezdxf.document import Drawing

from app.core.logging import get_logger
from app.graph.builder import SceneGraphBuilder
from app.schemas.common import BoundingBox, Detection

logger = get_logger(__name__)


class DXFParser:
    """Extract walls, rooms, doors, windows from DXF layers."""

    def __init__(self, layer_map: dict[str, list[str]] | None = None) -> None:
        self.layer_map = layer_map or {
            "walls": ["WALL", "WALLS", "A-WALL"],
            "doors": ["DOOR", "DOORS", "A-DOOR"],
            "windows": ["WINDOW", "WINDOWS", "A-GLAZ"],
            "rooms": ["ROOM", "ROOMS", "A-AREA"],
        }

    def load(self, path: Path) -> Drawing:
        return ezdxf.readfile(str(path))

    def _layer_matches(self, layer: str, keys: list[str]) -> bool:
        upper = layer.upper()
        return any(k.upper() in upper for k in keys)

    def _entity_bbox(self, entity: Any) -> BoundingBox | None:
        try:
            if entity.dxftype() == "LINE":
                x1, y1, _ = entity.dxf.start
                x2, y2, _ = entity.dxf.end
                return BoundingBox(
                    x1=min(x1, x2), y1=min(y1, y2), x2=max(x1, x2), y2=max(y1, y2)
                )
            if entity.dxftype() in ("LWPOLYLINE", "POLYLINE"):
                pts = [(p[0], p[1]) for p in entity.get_points("xy")]
                if not pts:
                    return None
                xs, ys = zip(*pts)
                return BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))
            if entity.dxftype() == "CIRCLE":
                c = entity.dxf.center
                r = entity.dxf.radius
                return BoundingBox(x1=c.x - r, y1=c.y - r, x2=c.x + r, y2=c.y + r)
            if entity.dxftype() == "INSERT":
                loc = entity.dxf.insert
                return BoundingBox(x1=loc.x - 5, y1=loc.y - 5, x2=loc.x + 5, y2=loc.y + 5)
        except Exception:  # noqa: BLE001
            return None
        return None

    def extract(self, path: Path) -> dict[str, list[Detection]]:
        doc = self.load(path)
        msp = doc.modelspace()
        buckets: dict[str, list[Detection]] = {
            "walls": [],
            "doors": [],
            "windows": [],
            "rooms": [],
        }

        for entity in msp:
            layer = getattr(entity.dxf, "layer", "0")
            bbox = self._entity_bbox(entity)
            if bbox is None:
                continue
            for kind, layers in self.layer_map.items():
                if self._layer_matches(layer, layers):
                    idx = len(buckets[kind])
                    buckets[kind].append(
                        Detection(
                            label=f"{kind[:-1]}_{idx}",
                            confidence=0.9,
                            bbox=bbox,
                            attributes={
                                "layer": layer,
                                "dxftype": entity.dxftype(),
                                "source": "dxf",
                            },
                        )
                    )
                    break

        # If no rooms layer, synthesize rooms from wall extents
        if not buckets["rooms"] and buckets["walls"]:
            xs, ys = [], []
            for w in buckets["walls"]:
                xs.extend([w.bbox.x1, w.bbox.x2])
                ys.extend([w.bbox.y1, w.bbox.y2])
            buckets["rooms"].append(
                Detection(
                    label="room_0",
                    confidence=0.5,
                    bbox=BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                    attributes={"synthetic": True, "source": "dxf"},
                )
            )

        logger.info(
            "dxf_parsed",
            path=str(path),
            walls=len(buckets["walls"]),
            rooms=len(buckets["rooms"]),
            doors=len(buckets["doors"]),
            windows=len(buckets["windows"]),
        )
        return buckets

    def to_scene_graph(self, path: Path, file_id: str = "") -> dict[str, Any]:
        entities = self.extract(path)
        builder = SceneGraphBuilder()
        _, schema = builder.build(
            rooms=entities["rooms"],
            walls=entities["walls"],
            doors=entities["doors"],
            windows=entities["windows"],
            file_id=file_id,
        )
        return schema.model_dump()