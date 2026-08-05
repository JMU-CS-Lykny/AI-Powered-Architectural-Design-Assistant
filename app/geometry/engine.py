"""Shapely-based geometry validation and spatial queries."""

from __future__ import annotations

from typing import Any

import networkx as nx
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union
from shapely.validation import explain_validity, make_valid

from app.core.logging import get_logger

logger = get_logger(__name__)


class GeometryEngine:
    """Polygon validation, overlap, area, adjacency, shortest path."""

    def __init__(self, min_room_area: float = 1.0, overlap_tolerance: float = 0.01) -> None:
        self.min_room_area = min_room_area
        self.overlap_tolerance = overlap_tolerance

    def polygon_from_bbox(self, bbox: dict[str, float]) -> Polygon:
        return box(bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"])

    def polygon_from_coords(self, coords: list[list[float]]) -> Polygon:
        if len(coords) < 3:
            raise ValueError("Polygon requires >= 3 coordinates")
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = make_valid(poly)
            if not isinstance(poly, Polygon):
                poly = poly.convex_hull  # type: ignore[assignment]
        return poly  # type: ignore[return-value]

    def validate_polygon(self, poly: Polygon) -> dict[str, Any]:
        valid = poly.is_valid and not poly.is_empty
        area = float(poly.area) if valid else 0.0
        return {
            "valid": valid and area >= self.min_room_area,
            "is_valid_geometry": poly.is_valid,
            "is_empty": poly.is_empty,
            "area": area,
            "bounds": list(poly.bounds),
            "explanation": explain_validity(poly) if not poly.is_valid else "Valid",
        }

    def detect_overlaps(self, polygons: dict[str, Polygon]) -> list[dict[str, Any]]:
        ids = list(polygons.keys())
        overlaps: list[dict[str, Any]] = []
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                inter = polygons[a].intersection(polygons[b])
                if inter.area > self.overlap_tolerance:
                    overlaps.append(
                        {
                            "a": a,
                            "b": b,
                            "overlap_area": float(inter.area),
                        }
                    )
        return overlaps

    def area(self, poly: Polygon) -> float:
        return float(poly.area)

    def bounding_box(self, poly: Polygon) -> dict[str, float]:
        minx, miny, maxx, maxy = poly.bounds
        return {"x1": minx, "y1": miny, "x2": maxx, "y2": maxy}

    def shortest_path(
        self,
        rooms: dict[str, Polygon],
        adjacency: list[tuple[str, str]],
        start: str,
        end: str,
    ) -> dict[str, Any]:
        """Shortest path on room-adjacency graph using centroid distances."""
        g = nx.Graph()
        centroids = {rid: poly.centroid for rid, poly in rooms.items()}
        for rid in rooms:
            g.add_node(rid)
        for a, b in adjacency:
            if a in centroids and b in centroids:
                dist = float(centroids[a].distance(centroids[b]))
                g.add_edge(a, b, weight=dist)
        if start not in g or end not in g:
            return {"path": [], "length": None, "error": "start/end not found"}
        try:
            path = nx.shortest_path(g, start, end, weight="weight")
            length = nx.shortest_path_length(g, start, end, weight="weight")
            return {"path": path, "length": float(length)}
        except nx.NetworkXNoPath:
            return {"path": [], "length": None, "error": "no path"}

    def room_adjacency(
        self, rooms: dict[str, Polygon], threshold: float = 5.0
    ) -> list[tuple[str, str, float]]:
        ids = list(rooms.keys())
        adj: list[tuple[str, str, float]] = []
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                dist = float(rooms[a].distance(rooms[b]))
                if dist <= threshold:
                    adj.append((a, b, dist))
        return adj

    def analyze_scene_graph(self, graph_payload: dict[str, Any]) -> dict[str, Any]:
        """Run full geometry suite on a serialized scene graph."""
        rooms: dict[str, Polygon] = {}
        validations: dict[str, Any] = {}
        for node in graph_payload.get("nodes", []):
            if node.get("type") != "room":
                continue
            geom = node.get("geometry", {})
            poly: Polygon | None = None
            if geom.get("polygon") and len(geom["polygon"]) >= 3:
                try:
                    poly = self.polygon_from_coords(geom["polygon"])
                except Exception:  # noqa: BLE001
                    poly = None
            if poly is None and geom.get("bbox"):
                poly = self.polygon_from_bbox(geom["bbox"])
            if poly is None:
                continue
            rooms[node["id"]] = poly
            validations[node["id"]] = self.validate_polygon(poly)

        overlaps = self.detect_overlaps(rooms)
        adjacency = self.room_adjacency(rooms)
        total_area = float(sum(p.area for p in rooms.values()))

        result = {
            "room_count": len(rooms),
            "total_area": total_area,
            "validations": validations,
            "overlaps": overlaps,
            "adjacency": [{"a": a, "b": b, "distance": d} for a, b, d in adjacency],
            "bounding_boxes": {rid: self.bounding_box(p) for rid, p in rooms.items()},
            "is_valid_layout": len(overlaps) == 0
            and all(v.get("valid") for v in validations.values()),
        }
        logger.info(
            "geometry_analysis",
            rooms=len(rooms),
            overlaps=len(overlaps),
            valid=result["is_valid_layout"],
        )
        return result

    def optimize_suggestions(self, analysis: dict[str, Any]) -> list[str]:
        suggestions: list[str] = []
        if analysis.get("overlaps"):
            suggestions.append("Resolve overlapping room polygons before export.")
        for rid, val in analysis.get("validations", {}).items():
            if not val.get("valid"):
                suggestions.append(f"Room {rid} failed validation: {val.get('explanation')}")
        if analysis.get("room_count", 0) < 2:
            suggestions.append("Layout has fewer than 2 rooms — consider adding spaces.")
        if not suggestions:
            suggestions.append("Geometry checks passed. Layout is export-ready.")
        return suggestions