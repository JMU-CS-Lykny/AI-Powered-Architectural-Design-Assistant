"""Export scene graphs to DXF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezdxf

from app.core.logging import get_logger

logger = get_logger(__name__)

LAYER_BY_TYPE = {
    "room": "A-AREA",
    "wall": "A-WALL",
    "door": "A-DOOR",
    "window": "A-GLAZ",
    "car": "A-PARK",
    "pool": "A-POOL",
    "furniture": "A-FURN",
}


class DXFExporter:
    """Write architectural entities from a scene graph into DXF."""

    def export(
        self,
        scene_graph: dict[str, Any],
        output_path: Path,
        scale: float = 1.0,
    ) -> Path:
        doc = ezdxf.new("R2010")
        for layer in set(LAYER_BY_TYPE.values()):
            if layer not in doc.layers:
                doc.layers.add(layer)
        msp = doc.modelspace()

        for node in scene_graph.get("nodes", []):
            ntype = node.get("type", "room")
            layer = LAYER_BY_TYPE.get(ntype, "0")
            bbox = node.get("geometry", {}).get("bbox") or {}
            poly = node.get("geometry", {}).get("polygon")

            if poly and len(poly) >= 2:
                points = [(float(p[0]) * scale, float(p[1]) * scale) for p in poly]
                if ntype == "wall" and len(points) == 2:
                    msp.add_line(points[0], points[1], dxfattribs={"layer": layer})
                else:
                    if points[0] != points[-1]:
                        points.append(points[0])
                    msp.add_lwpolyline(points, dxfattribs={"layer": layer, "closed": True})
            elif bbox:
                x1, y1 = bbox["x1"] * scale, bbox["y1"] * scale
                x2, y2 = bbox["x2"] * scale, bbox["y2"] * scale
                msp.add_lwpolyline(
                    [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)],
                    dxfattribs={"layer": layer, "closed": True},
                )

            # Label
            if bbox:
                cx = ((bbox["x1"] + bbox["x2"]) / 2) * scale
                cy = ((bbox["y1"] + bbox["y2"]) / 2) * scale
                text = msp.add_text(
                    node.get("label", node["id"]),
                    dxfattribs={"layer": layer, "height": 8 * scale},
                )
                # ezdxf API varies by version — prefer set_placement, fallback insert
                if hasattr(text, "set_placement"):
                    text.set_placement((cx, cy))
                else:
                    text.dxf.insert = (cx, cy)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        doc.saveas(str(output_path))
        logger.info("dxf_exported", path=str(output_path))
        return output_path
