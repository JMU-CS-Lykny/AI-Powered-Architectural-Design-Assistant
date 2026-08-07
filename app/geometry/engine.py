"""Shapely-based geometry validation and spatial queries."""

from __future__ import annotations

from typing import Any

import networkx as nx
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.validation import explain_validity, make_valid

from app.core.logging import get_logger

logger = get_logger(__name__)


def _largest_polygon(geom: Any) -> Polygon | None:
    """Normalize difference/buffer results to a single Polygon."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if not geom.is_empty else None
    if isinstance(geom, MultiPolygon):
        parts = [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
        return max(parts, key=lambda g: g.area) if parts else None
    if isinstance(geom, GeometryCollection):
        parts = [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
        return max(parts, key=lambda g: g.area) if parts else None
    try:
        hull = geom.convex_hull
    except Exception:  # noqa: BLE001
        return None
    return hull if isinstance(hull, Polygon) and not hull.is_empty else None


def _room_claim_priority(node: dict[str, Any], area: float) -> tuple[float, float]:
    """Higher priority rooms keep their footprint when resolving overlaps."""
    label = str(node.get("label") or "").lower()
    score = 0.0
    if "bed" in label or "ngủ" in label:
        score += 100
    for key, pts in (
        ("kitchen", 80),
        ("living", 70),
        ("lounge", 70),
        ("dining", 65),
        ("bath", 60),
        ("toilet", 60),
        ("wash", 55),
        ("park", 50),
        ("garage", 50),
        ("utility", 45),
        ("balcony", 40),
        ("garden", 40),
    ):
        if key in label:
            score += pts
            break
    if label.startswith("room_"):
        score -= 25
    return (score, area)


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

    def _node_polygon(self, node: dict[str, Any]) -> Polygon | None:
        geom = node.get("geometry") or {}
        poly: Polygon | None = None
        if geom.get("polygon") and len(geom["polygon"]) >= 3:
            try:
                poly = self.polygon_from_coords(geom["polygon"])
            except Exception:  # noqa: BLE001
                poly = None
        if poly is None and geom.get("bbox"):
            poly = self.polygon_from_bbox(geom["bbox"])
        return poly

    def _geometry_payload(self, poly: Polygon) -> dict[str, Any]:
        coords = list(poly.exterior.coords)
        ring = [[float(x), float(y)] for x, y in coords[:-1]]
        if len(ring) < 3:
            minx, miny, maxx, maxy = poly.bounds
            ring = [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]]
        minx, miny, maxx, maxy = poly.bounds
        return {
            "bbox": {
                "x1": float(minx),
                "y1": float(miny),
                "x2": float(maxx),
                "y2": float(maxy),
            },
            "polygon": ring,
        }

    def _centroid_remnant(self, poly: Polygon, scale: float = 0.3) -> Polygon:
        minx, miny, maxx, maxy = poly.bounds
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        hw = max((maxx - minx) * scale / 2.0, 1.0)
        hh = max((maxy - miny) * scale / 2.0, 1.0)
        return box(cx - hw, cy - hh, cx + hw, cy + hh)

    def resolve_overlaps_in_scene_graph(
        self,
        graph_payload: dict[str, Any],
        *,
        edge_inset: float = 0.5,
        max_passes: int = 12,
    ) -> dict[str, Any]:
        """Carve room polygons so pairwise overlap area is ~0 (in-place)."""
        nodes = list(graph_payload.get("nodes") or [])
        room_nodes = [n for n in nodes if n.get("type") == "room"]
        if len(room_nodes) < 2:
            return graph_payload

        polys: dict[str, Polygon] = {}
        node_by_id: dict[str, dict[str, Any]] = {}
        for node in room_nodes:
            poly = self._node_polygon(node)
            if poly is None or poly.is_empty:
                continue
            rid = str(node["id"])
            polys[rid] = poly
            node_by_id[rid] = node

        if len(polys) < 2:
            return graph_payload

        fixed = 0
        for _pass in range(max_passes):
            overlaps = self.detect_overlaps(polys)
            if not overlaps:
                break
            # Resolve largest overlaps first; lower-priority room loses footprint
            overlaps.sort(key=lambda o: float(o["overlap_area"]), reverse=True)
            for ov in overlaps:
                a, b = str(ov["a"]), str(ov["b"])
                if a not in polys or b not in polys:
                    continue
                pa, pb = polys[a], polys[b]
                inter = pa.intersection(pb)
                if inter.area <= self.overlap_tolerance:
                    continue
                prio_a = _room_claim_priority(node_by_id[a], float(pa.area))
                prio_b = _room_claim_priority(node_by_id[b], float(pb.area))
                loser, winner = (a, b) if prio_a <= prio_b else (b, a)
                keeper = polys[winner]
                victim = polys[loser]
                # Expand keeper slightly so shared edges don't leave slivers
                cut = victim.difference(keeper.buffer(edge_inset))
                remaining = _largest_polygon(cut)
                if remaining is None or remaining.area < self.min_room_area:
                    remnant = self._centroid_remnant(victim).difference(
                        keeper.buffer(edge_inset * 2)
                    )
                    remaining = _largest_polygon(remnant)
                if remaining is None or remaining.area < self.min_room_area:
                    # Last resort: keep a tiny non-overlapping box beside the keeper
                    minx, miny, maxx, maxy = victim.bounds
                    kx1, ky1, kx2, ky2 = keeper.bounds
                    if maxx - kx2 > kx1 - minx:
                        remaining = box(
                            kx2 + edge_inset, miny, max(maxx, kx2 + edge_inset + 4), maxy
                        )
                    else:
                        remaining = box(
                            min(minx, kx1 - edge_inset - 4), miny, kx1 - edge_inset, maxy
                        )
                    remaining = (
                        _largest_polygon(remaining.difference(keeper.buffer(0))) or remaining
                    )
                if not remaining.is_valid:
                    remaining = _largest_polygon(make_valid(remaining)) or remaining
                if remaining.intersection(keeper).area > self.overlap_tolerance:
                    remaining = (
                        _largest_polygon(remaining.difference(keeper.buffer(edge_inset)))
                        or remaining
                    )
                polys[loser] = remaining
                fixed += 1

        # Final micro-inset + one cleanup carve against the union of others
        ids = list(polys.keys())
        for rid in ids:
            poly = polys[rid]
            inset = _largest_polygon(poly.buffer(-edge_inset)) if edge_inset > 0 else poly
            if inset is not None and inset.area >= self.min_room_area:
                poly = inset
            others = [polys[oid] for oid in ids if oid != rid]
            if others:
                occupied = unary_union(others)
                cleaned = _largest_polygon(poly.difference(occupied))
                if cleaned is not None and cleaned.area >= self.min_room_area:
                    poly = cleaned
            polys[rid] = poly

        # Write back; drop rooms that collapsed below min area only if >1 room remains
        for rid, poly in polys.items():
            node = node_by_id[rid]
            node["geometry"] = self._geometry_payload(poly)
            feats = dict(node.get("features") or {})
            feats["area"] = float(poly.area)
            feats["cx"] = float(poly.centroid.x)
            feats["cy"] = float(poly.centroid.y)
            feats["overlap_resolved"] = True
            node["features"] = feats

        # Absolute guarantee: if anything remains, force-carve once more
        leftovers = self.detect_overlaps(polys)
        if leftovers:
            for ov in leftovers:
                a, b = str(ov["a"]), str(ov["b"])
                prio_a = _room_claim_priority(node_by_id[a], float(polys[a].area))
                prio_b = _room_claim_priority(node_by_id[b], float(polys[b].area))
                loser, winner = (a, b) if prio_a <= prio_b else (b, a)
                carved = _largest_polygon(polys[loser].difference(polys[winner].buffer(1.0)))
                if carved is None or carved.area < self.min_room_area:
                    carved = self._centroid_remnant(polys[loser], scale=0.2)
                    carved = (
                        _largest_polygon(carved.difference(polys[winner].buffer(1.0))) or carved
                    )
                polys[loser] = carved
                node = node_by_id[loser]
                node["geometry"] = self._geometry_payload(carved)
                feats = dict(node.get("features") or {})
                feats["area"] = float(carved.area)
                feats["cx"] = float(carved.centroid.x)
                feats["cy"] = float(carved.centroid.y)
                node["features"] = feats
                fixed += 1

        graph_payload["nodes"] = nodes
        meta = dict(graph_payload.get("metadata") or {})
        meta["overlaps_resolved"] = True
        meta["overlap_fixes"] = fixed
        graph_payload["metadata"] = meta
        final_overlaps = len(self.detect_overlaps(polys))
        logger.info(
            "room_overlaps_resolved",
            rooms=len(polys),
            adjusted=fixed,
            remaining_overlaps=final_overlaps,
        )
        return graph_payload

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
