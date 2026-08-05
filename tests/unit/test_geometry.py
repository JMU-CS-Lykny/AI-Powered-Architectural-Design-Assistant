"""Geometry engine tests."""

from __future__ import annotations

from app.geometry.engine import GeometryEngine
from shapely.geometry import box


def test_validate_and_overlap():
    engine = GeometryEngine(min_room_area=1.0, overlap_tolerance=0.01)
    a = box(0, 0, 10, 10)
    b = box(5, 5, 15, 15)
    c = box(20, 20, 30, 30)
    assert engine.validate_polygon(a)["valid"]
    overlaps = engine.detect_overlaps({"a": a, "b": b, "c": c})
    assert len(overlaps) == 1
    assert engine.area(a) == 100


def test_adjacency_and_shortest_path():
    engine = GeometryEngine()
    rooms = {
        "r1": box(0, 0, 10, 10),
        "r2": box(11, 0, 20, 10),
        "r3": box(21, 0, 30, 10),
    }
    adj = engine.room_adjacency(rooms, threshold=2.0)
    assert len(adj) >= 2
    pairs = [(a, b) for a, b, _ in adj]
    path = engine.shortest_path(rooms, pairs, "r1", "r3")
    assert path["path"][0] == "r1"
    assert path["path"][-1] == "r3"


def test_resolve_overlaps_clears_layout():
    engine = GeometryEngine(min_room_area=1.0, overlap_tolerance=0.01)
    graph = {
        "file_id": "overlap",
        "nodes": [
            {
                "id": "bedroom",
                "type": "room",
                "label": "Bedroom 1",
                "features": {"area": 100},
                "geometry": {
                    "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
                    "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                },
            },
            {
                "id": "kitchen",
                "type": "room",
                "label": "Kitchen",
                "features": {"area": 100},
                "geometry": {
                    "bbox": {"x1": 5, "y1": 5, "x2": 15, "y2": 15},
                    "polygon": [[5, 5], [15, 5], [15, 15], [5, 15]],
                },
            },
            {
                "id": "living",
                "type": "room",
                "label": "Living",
                "features": {"area": 100},
                "geometry": {
                    "bbox": {"x1": 20, "y1": 20, "x2": 30, "y2": 30},
                    "polygon": [[20, 20], [30, 20], [30, 30], [20, 30]],
                },
            },
        ],
        "edges": [],
    }
    assert len(engine.analyze_scene_graph(graph)["overlaps"]) == 1
    fixed = engine.resolve_overlaps_in_scene_graph(graph)
    report = engine.analyze_scene_graph(fixed)
    assert report["overlaps"] == []
    assert report["is_valid_layout"] is True
    assert fixed["metadata"]["overlaps_resolved"] is True
