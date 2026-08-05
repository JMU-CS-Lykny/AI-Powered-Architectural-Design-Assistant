"""Export scene graphs to SVG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import svgwrite

from app.core.logging import get_logger

logger = get_logger(__name__)

TYPE_COLORS = {
    "room": "#D6EAF8",
    "wall": "#2C3E50",
    "door": "#E74C3C",
    "window": "#3498DB",
    "car": "#C45C26",
    "pool": "#2A9FD8",
    "furniture": "#3D4F5F",
}


class SVGExporter:
    """Render a scene graph as an SVG floor-plan preview."""

    def export(
        self,
        scene_graph: dict[str, Any],
        output_path: Path,
        scale: float = 1.0,
    ) -> Path:
        nodes = scene_graph.get("nodes", [])
        # Compute canvas bounds
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        for node in nodes:
            bbox = node.get("geometry", {}).get("bbox") or {}
            if not bbox:
                continue
            min_x = min(min_x, bbox.get("x1", 0))
            min_y = min(min_y, bbox.get("y1", 0))
            max_x = max(max_x, bbox.get("x2", 0))
            max_y = max(max_y, bbox.get("y2", 0))

        if min_x == float("inf"):
            min_x = min_y = 0
            max_x = max_y = 800

        width = max((max_x - min_x) * scale + 40, 200)
        height = max((max_y - min_y) * scale + 40, 200)
        dwg = svgwrite.Drawing(str(output_path), size=(f"{width}px", f"{height}px"))
        dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill="#FAFAFA"))

        pad = 20

        def tx(x: float) -> float:
            return (x - min_x) * scale + pad

        def ty(y: float) -> float:
            return (y - min_y) * scale + pad

        # Edges first
        node_centers = {}
        for node in nodes:
            bbox = node.get("geometry", {}).get("bbox") or {}
            if bbox:
                node_centers[node["id"]] = (
                    tx((bbox["x1"] + bbox["x2"]) / 2),
                    ty((bbox["y1"] + bbox["y2"]) / 2),
                )

        for edge in scene_graph.get("edges", []):
            a, b = edge.get("source"), edge.get("target")
            if a in node_centers and b in node_centers:
                dwg.add(
                    dwg.line(
                        start=node_centers[a],
                        end=node_centers[b],
                        stroke="#BDC3C7",
                        stroke_width=1,
                        opacity=0.6,
                    )
                )

        for node in nodes:
            ntype = node.get("type", "room")
            color = TYPE_COLORS.get(ntype, "#CCCCCC")
            bbox = node.get("geometry", {}).get("bbox") or {}
            poly = node.get("geometry", {}).get("polygon")
            if poly and len(poly) >= 3 and ntype == "room":
                points = [(tx(p[0]), ty(p[1])) for p in poly]
                dwg.add(
                    dwg.polygon(
                        points=points,
                        fill=color,
                        stroke="#2C3E50",
                        stroke_width=2,
                        opacity=0.85,
                    )
                )
            elif bbox:
                dwg.add(
                    dwg.rect(
                        insert=(tx(bbox["x1"]), ty(bbox["y1"])),
                        size=(
                            max((bbox["x2"] - bbox["x1"]) * scale, 1),
                            max((bbox["y2"] - bbox["y1"]) * scale, 1),
                        ),
                        fill=color if ntype == "room" else "none",
                        stroke=color,
                        stroke_width=2 if ntype != "room" else 1,
                    )
                )
            if node["id"] in node_centers:
                cx, cy = node_centers[node["id"]]
                dwg.add(
                    dwg.text(
                        node.get("label", node["id"]),
                        insert=(cx, cy),
                        font_size="12px",
                        font_family="Segoe UI, sans-serif",
                        text_anchor="middle",
                        fill="#1A1A1A",
                    )
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        dwg.save()
        logger.info("svg_exported", path=str(output_path))
        return output_path
