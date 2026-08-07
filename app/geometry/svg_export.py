"""Export scene graphs to SVG (optionally underlaid with the source floor-plan image)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import svgwrite

from app.core.logging import get_logger

logger = get_logger(__name__)

TYPE_COLORS = {
    "room": "#5B8DEF",
    "wall": "#1C1917",
    "door": "#E74C3C",
    "window": "#3498DB",
    "car": "#C45C26",
    "pool": "#2A9FD8",
    "furniture": "#3D4F5F",
}

_DRAW_ORDER = ("room", "pool", "furniture", "car", "wall", "door", "window")


def _human_label(label: str, ntype: str) -> str:
    text = (label or "").strip()
    if not text:
        return ntype
    lower = text.lower()
    if lower.startswith("room_") or lower.startswith("window_") or lower.startswith("door_"):
        # Prefer readable tokens after prefix
        parts = text.replace("_", " ").split()
        if len(parts) >= 2 and parts[-1][0].isalpha():
            return " ".join(parts[1:])[:28]
        return ntype.title()
    if lower.startswith("furniture_"):
        return text.split("_", 1)[-1].replace("_", " ")[:28]
    return text[:28]


class SVGExporter:
    """Render a scene graph as an SVG floor-plan preview."""

    def export(
        self,
        scene_graph: dict[str, Any],
        output_path: Path,
        scale: float = 1.0,
        image_path: str | Path | None = None,
    ) -> Path:
        nodes = list(scene_graph.get("nodes", []))
        underlay: bytes | None = None
        img_w = img_h = 0

        path = Path(image_path) if image_path else None
        if path and path.exists():
            image = cv2.imread(str(path))
            if image is not None:
                img_h, img_w = image.shape[:2]
                ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    underlay = buf.tobytes()

        if underlay and img_w > 0 and img_h > 0:
            min_x = min_y = 0.0
            max_x = float(img_w)
            max_y = float(img_h)
            pad = 0.0
            width = max_x * scale
            height = max_y * scale
        else:
            min_x = min_y = float("inf")
            max_x = max_y = float("-inf")
            for node in nodes:
                bbox = node.get("geometry", {}).get("bbox") or {}
                if not bbox:
                    continue
                min_x = min(min_x, float(bbox.get("x1", 0)))
                min_y = min(min_y, float(bbox.get("y1", 0)))
                max_x = max(max_x, float(bbox.get("x2", 0)))
                max_y = max(max_y, float(bbox.get("y2", 0)))
            if min_x == float("inf"):
                min_x = min_y = 0
                max_x = max_y = 800
            pad = 24
            width = max((max_x - min_x) * scale + pad * 2, 200)
            height = max((max_y - min_y) * scale + pad * 2, 200)

        dwg = svgwrite.Drawing(
            str(output_path),
            size=(f"{width:.1f}px", f"{height:.1f}px"),
            viewBox=f"0 0 {width:.1f} {height:.1f}",
        )
        dwg.attribs["preserveAspectRatio"] = "xMidYMid meet"
        dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill="#FAFAFA"))

        def tx(x: float) -> float:
            return (x - min_x) * scale + pad

        def ty(y: float) -> float:
            return (y - min_y) * scale + pad

        if underlay and img_w > 0:
            href = "data:image/jpeg;base64," + base64.b64encode(underlay).decode("ascii")
            dwg.add(
                dwg.image(
                    href=href,
                    insert=(0, 0),
                    size=(width, height),
                    opacity=1.0,
                )
            )
            # Soft white veil so overlays remain readable
            dwg.add(
                dwg.rect(
                    insert=(0, 0),
                    size=(width, height),
                    fill="#FFFFFF",
                    opacity=0.12,
                )
            )

        def sort_key(node: dict[str, Any]) -> tuple[int, str]:
            ntype = node.get("type", "room")
            try:
                return (_DRAW_ORDER.index(ntype), node.get("id", ""))
            except ValueError:
                return (len(_DRAW_ORDER), node.get("id", ""))

        def _is_thin_wall(bbox: dict[str, Any]) -> bool:
            w = abs(float(bbox.get("x2", 0)) - float(bbox.get("x1", 0)))
            h = abs(float(bbox.get("y2", 0)) - float(bbox.get("y1", 0)))
            thin, long = min(w, h), max(w, h)
            # Reject fat blobs (e.g. center gutter between dual plans)
            return thin > 0 and thin <= 22 and long >= thin * 3.5

        walls = [
            n
            for n in nodes
            if n.get("type") == "wall"
            and _is_thin_wall((n.get("geometry") or {}).get("bbox") or {})
        ]
        walls.sort(
            key=lambda n: float((n.get("features") or {}).get("area") or 0),
            reverse=True,
        )
        wall_keep = {id(n) for n in walls[:24]}

        # Prefer named rooms for labels; skip generic duplicates that share a center
        seen_label_cells: set[tuple[int, int, str]] = set()

        for node in sorted(nodes, key=sort_key):
            ntype = node.get("type", "room")
            if ntype == "wall" and id(node) not in wall_keep:
                continue
            # With plan underlay, skip wall fills entirely — plan already has walls
            if ntype == "wall" and underlay:
                continue
            color = TYPE_COLORS.get(ntype, "#CCCCCC")
            bbox = node.get("geometry", {}).get("bbox") or {}
            label = _human_label(str(node.get("label") or node.get("id") or ""), ntype)
            if not bbox:
                continue

            x1, y1 = tx(float(bbox["x1"])), ty(float(bbox["y1"]))
            w = max((float(bbox["x2"]) - float(bbox["x1"])) * scale, 1)
            h = max((float(bbox["y2"]) - float(bbox["y1"])) * scale, 1)

            if ntype == "room":
                dwg.add(
                    dwg.rect(
                        insert=(x1, y1),
                        size=(w, h),
                        fill=color,
                        stroke="#1C1917",
                        stroke_width=1,
                        opacity=0.2 if underlay else 0.5,
                    )
                )
            elif ntype == "wall":
                dwg.add(
                    dwg.rect(
                        insert=(x1, y1),
                        size=(w, h),
                        fill=color,
                        stroke=color,
                        stroke_width=1,
                        opacity=0.75,
                    )
                )
            elif ntype in ("door", "window"):
                dwg.add(
                    dwg.rect(
                        insert=(x1, y1),
                        size=(w, h),
                        fill=color,
                        stroke=color,
                        stroke_width=1,
                        opacity=0.55 if underlay else 0.8,
                    )
                )
            elif ntype in ("car", "furniture", "pool"):
                dwg.add(
                    dwg.rect(
                        insert=(x1, y1),
                        size=(w, h),
                        fill="none",
                        stroke=color,
                        stroke_width=1.5,
                        opacity=0.9,
                    )
                )

            if ntype in ("room", "car"):
                cx = x1 + w / 2
                cy = y1 + h / 2
                cell = (int(cx // 40), int(cy // 28), label.lower())
                if cell in seen_label_cells:
                    continue
                seen_label_cells.add(cell)
                dwg.add(
                    dwg.text(
                        label,
                        insert=(cx, cy),
                        font_size="11px" if ntype == "room" else "10px",
                        font_family="Segoe UI, sans-serif",
                        font_weight="600" if ntype == "room" else "400",
                        text_anchor="middle",
                        dominant_baseline="middle",
                        fill="#111111",
                    )
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        dwg.save()
        logger.info("svg_exported", path=str(output_path), underlay=bool(underlay))
        return output_path
