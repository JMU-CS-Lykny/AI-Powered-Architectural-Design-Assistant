"""Layout application from natural-language requirements."""

from __future__ import annotations

from app.geometry.layout_apply import apply_design_requirements


def _room(rid: str, label: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {
        "id": rid,
        "type": "room",
        "label": label,
        "features": {"cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "area": (x2 - x1) * (y2 - y1)},
        "geometry": {
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        },
    }


def test_synthesize_when_sparse_rooms():
    graph = {
        "file_id": "t1",
        "nodes": [
            _room("room_0", "Living Room", 0, 0, 200, 160),
            _room("room_1", "Bath", 200, 0, 280, 160),
        ],
        "edges": [],
    }
    out = apply_design_requirements(
        graph,
        requirements="Thiết kế căn hộ 100m², 3 phòng ngủ, tối ưu ánh sáng tự nhiên.",
        prompt="Optimize this floor plan",
    )
    rooms = [n for n in out["nodes"] if n["type"] == "room"]
    bedrooms = [n for n in rooms if "Bedroom" in n["label"]]
    assert len(bedrooms) == 3
    assert out.get("metadata", {}).get("layout_mode") == "synthesize"


def test_refine_preserves_rich_detection():
    graph = {
        "file_id": "t2",
        "nodes": [
            _room("r0", "PARKING", 0, 120, 60, 200),
            _room("r1", "LIVING", 60, 100, 160, 200),
            _room("r2", "KITCHEN", 0, 0, 70, 80),
            _room("r3", "BEDROOM", 100, 0, 180, 70),
            _room("r4", "LOUNGE", 200, 120, 300, 200),
            _room("r5", "BEDROOM", 240, 0, 320, 70),
            {
                "id": "car_0",
                "type": "car",
                "label": "car",
                "features": {"cx": 30, "cy": 160, "area": 400},
                "geometry": {"bbox": {"x1": 10, "y1": 140, "x2": 50, "y2": 180}},
            },
        ],
        "edges": [],
    }
    out = apply_design_requirements(
        graph,
        requirements="3 bedrooms, improve natural lighting",
        prompt="Optimize",
    )
    assert out.get("metadata", {}).get("layout_mode") == "refine"
    assert any(n["type"] == "car" for n in out["nodes"])
    bedrooms = [n for n in out["nodes"] if n["type"] == "room" and "Bedroom" in n["label"]]
    assert len(bedrooms) >= 3
    assert any(n["type"] == "room" and "KITCHEN" in n["label"].upper() for n in out["nodes"])
