"""Apply structured design requirements onto a scene-graph layout."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.core.logging import get_logger
from app.llm.requirements import DesignRequirements, parse_requirements

logger = get_logger(__name__)

_PROTECTED = (
    "kitchen",
    "bath",
    "toilet",
    "wash",
    "parking",
    "garage",
    "utility",
    "lobby",
    "stair",
    "void",
    "balcony",
    "garden",
    "passage",
    "corridor",
)


def _bbox(node: dict[str, Any]) -> dict[str, float] | None:
    bbox = (node.get("geometry") or {}).get("bbox") or {}
    if not bbox or "x1" not in bbox:
        return None
    return {
        "x1": float(bbox["x1"]),
        "y1": float(bbox["y1"]),
        "x2": float(bbox["x2"]),
        "y2": float(bbox["y2"]),
    }


def _rect(x1: float, y1: float, x2: float, y2: float) -> dict[str, Any]:
    return {
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    }


def _is_bedroom(label: str) -> bool:
    lower = label.lower()
    return "bed" in lower or "ngủ" in lower


def _is_protected(label: str) -> bool:
    lower = label.lower()
    return any(p in lower for p in _PROTECTED)


def _footprint(nodes: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    room_boxes: list[dict[str, float]] = []
    for n in nodes:
        if n.get("type") != "room":
            continue
        box = _bbox(n)
        if box is not None:
            room_boxes.append(box)
    if not room_boxes:
        return None
    return (
        min(b["x1"] for b in room_boxes),
        min(b["y1"] for b in room_boxes),
        max(b["x2"] for b in room_boxes),
        max(b["y2"] for b in room_boxes),
    )


def _room_node(rid: str, label: str, x1: float, y1: float, x2: float, y2: float) -> dict[str, Any]:
    geom = _rect(x1, y1, x2, y2)
    return {
        "id": rid,
        "type": "room",
        "label": label,
        "features": {
            "confidence": 0.9,
            "area": abs(x2 - x1) * abs(y2 - y1),
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "synthetic_layout": True,
        },
        "geometry": geom,
    }


def _opening_node(
    oid: str, ntype: str, label: str, x1: float, y1: float, x2: float, y2: float
) -> dict[str, Any]:
    geom = _rect(x1, y1, x2, y2)
    return {
        "id": oid,
        "type": ntype,
        "label": label,
        "features": {
            "confidence": 0.85,
            "area": abs(x2 - x1) * abs(y2 - y1),
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "synthetic_layout": True,
        },
        "geometry": geom,
    }


def _wall_node(wid: str, x1: float, y1: float, x2: float, y2: float) -> dict[str, Any]:
    pad = 3.0
    return {
        "id": wid,
        "type": "wall",
        "label": wid,
        "features": {
            "confidence": 0.9,
            "area": abs(x2 - x1 + 2 * pad) * abs(y2 - y1 + 2 * pad),
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "synthetic_layout": True,
        },
        "geometry": _rect(
            min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad
        ),
    }


def _rebuild_edges(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rooms = [n for n in nodes if n.get("type") == "room"]
    openings = [n for n in nodes if n.get("type") in ("door", "window")]
    edges: list[dict[str, Any]] = []

    def dist(a: dict[str, float], b: dict[str, float]) -> float:
        dx = max(0.0, max(a["x1"] - b["x2"], b["x1"] - a["x2"]))
        dy = max(0.0, max(a["y1"] - b["y2"], b["y1"] - a["y2"]))
        return (dx * dx + dy * dy) ** 0.5

    def contains(outer: dict[str, float], inner: dict[str, float], pad: float = 12.0) -> bool:
        return (
            outer["x1"] - pad <= inner["x1"]
            and outer["y1"] - pad <= inner["y1"]
            and outer["x2"] + pad >= inner["x2"]
            and outer["y2"] + pad >= inner["y2"]
        )

    for i, a in enumerate(rooms):
        ba = _bbox(a)
        if not ba:
            continue
        for b in rooms[i + 1 :]:
            bb = _bbox(b)
            if not bb:
                continue
            d = dist(ba, bb)
            if d <= 24:
                edges.append(
                    {
                        "source": a["id"],
                        "target": b["id"],
                        "relation": "adjacent",
                        "weight": 1.0 / (1.0 + d),
                    }
                )

    for room in rooms:
        rb = _bbox(room)
        if not rb:
            continue
        for op in openings:
            ob = _bbox(op)
            if not ob:
                continue
            if contains(rb, ob) or dist(rb, ob) < 28:
                edges.append(
                    {
                        "source": room["id"],
                        "target": op["id"],
                        "relation": "contains",
                        "weight": 1.0,
                    }
                )

    doors = [n for n in openings if n.get("type") == "door"]
    for door in doors:
        db = _bbox(door)
        if not db:
            continue
        nearby = []
        for room in rooms:
            rb = _bbox(room)
            if not rb:
                continue
            d = dist(db, rb)
            if d <= 45:
                nearby.append((room["id"], d))
        nearby.sort(key=lambda x: x[1])
        if len(nearby) >= 2:
            edges.append(
                {
                    "source": nearby[0][0],
                    "target": nearby[1][0],
                    "relation": "connected",
                    "weight": 1.0,
                }
            )
        for rid, d in nearby[:2]:
            edges.append(
                {
                    "source": door["id"],
                    "target": rid,
                    "relation": "connected",
                    "weight": 1.0 / (1.0 + d),
                }
            )
    return edges


def _ensure_daylight_windows(
    nodes: list[dict[str, Any]], fp: tuple[float, float, float, float]
) -> None:
    x1, y1, x2, y2 = fp
    rooms = [n for n in nodes if n.get("type") == "room"]
    windows = [n for n in nodes if n.get("type") == "window"]
    win_t = max(6.0, (y2 - y1) * 0.02)
    for room in rooms:
        label = str(room.get("label", "")).lower()
        if "toilet" in label or "bath" in label or "wash" in label or "utility" in label:
            continue
        rb = _bbox(room)
        if not rb:
            continue
        has_win = False
        for wnode in windows:
            wb = _bbox(wnode)
            if not wb:
                continue
            wcx = (wb["x1"] + wb["x2"]) / 2
            on_facade = abs(wb["y1"] - y1) < win_t * 3 or abs(wb["y2"] - y2) < win_t * 3
            aligned = rb["x1"] - 10 <= wcx <= rb["x2"] + 10
            if on_facade and aligned:
                has_win = True
                break
        if has_win:
            continue
        cx = (rb["x1"] + rb["x2"]) / 2
        half = max(10.0, (rb["x2"] - rb["x1"]) * 0.18)
        near_top = abs(rb["y1"] - y1) < abs(rb["y2"] - y2)
        wy = y1 if near_top else y2 - win_t
        nodes.append(
            _opening_node(
                f"window_light_{room['id']}",
                "window",
                f"window_{room.get('label', room['id'])}",
                cx - half,
                wy,
                cx + half,
                wy + win_t,
            )
        )


def _refine_existing(
    graph: dict[str, Any],
    parsed: DesignRequirements,
    target_beds: int,
) -> dict[str, Any]:
    """Keep detected geometry; relabel/add bedrooms and daylight windows as needed."""
    nodes = list(graph.get("nodes") or [])
    rooms = [n for n in nodes if n.get("type") == "room"]
    bedrooms = [n for n in rooms if _is_bedroom(str(n.get("label", "")))]
    bed_idx = len(bedrooms)

    # Normalize bedroom labels
    for i, room in enumerate(bedrooms, start=1):
        room["label"] = f"Bedroom {i}"

    missing = max(0, target_beds - bed_idx)
    if missing:
        candidates = [
            n
            for n in rooms
            if not _is_bedroom(str(n.get("label", "")))
            and not _is_protected(str(n.get("label", "")))
            and "living" not in str(n.get("label", "")).lower()
            and "lounge" not in str(n.get("label", "")).lower()
            and "dining" not in str(n.get("label", "")).lower()
        ]
        # Prefer larger rooms
        candidates.sort(
            key=lambda n: float((n.get("features") or {}).get("area") or 0),
            reverse=True,
        )
        for room in candidates[:missing]:
            bed_idx += 1
            room["label"] = f"Bedroom {bed_idx}"
            feats = dict(room.get("features") or {})
            feats["relabeled_bedroom"] = True
            room["features"] = feats

        # Still short? subdivide the largest living/lounge room
        still = max(0, target_beds - bed_idx)
        if still:
            livings = [
                n
                for n in rooms
                if any(k in str(n.get("label", "")).lower() for k in ("living", "lounge", "dining"))
            ] or sorted(
                rooms,
                key=lambda n: float((n.get("features") or {}).get("area") or 0),
                reverse=True,
            )[:1]
            for living in livings:
                if still <= 0:
                    break
                rb = _bbox(living)
                if not rb:
                    continue
                mid_x = (rb["x1"] + rb["x2"]) / 2
                # Shrink living to left half; add bedroom on right
                living["geometry"] = _rect(rb["x1"], rb["y1"], mid_x - 2, rb["y2"])
                living["features"] = {
                    **(living.get("features") or {}),
                    "area": (mid_x - 2 - rb["x1"]) * (rb["y2"] - rb["y1"]),
                    "cx": (rb["x1"] + mid_x - 2) / 2,
                    "cy": (rb["y1"] + rb["y2"]) / 2,
                }
                bed_idx += 1
                nodes.append(
                    _room_node(
                        f"room_bedroom_{bed_idx}",
                        f"Bedroom {bed_idx}",
                        mid_x + 2,
                        rb["y1"],
                        rb["x2"],
                        rb["y2"],
                    )
                )
                still -= 1

    fp = _footprint(nodes)
    if (parsed.improve_lighting or parsed.optimize_layout) and fp:
        _ensure_daylight_windows(nodes, fp)

    # Cap noisy walls for readability (keep longest)
    walls = [n for n in nodes if n.get("type") == "wall"]
    others = [n for n in nodes if n.get("type") != "wall"]
    walls.sort(key=lambda n: float((n.get("features") or {}).get("area") or 0), reverse=True)
    nodes = others + walls[:16]

    graph["nodes"] = nodes
    graph["edges"] = _rebuild_edges(nodes)
    meta = dict(graph.get("metadata") or {})
    meta["layout_applied"] = True
    meta["layout_mode"] = "refine"
    meta["target_bedrooms"] = target_beds
    graph["metadata"] = meta
    logger.info(
        "layout_requirements_refined",
        bedrooms=sum(
            1 for n in nodes if n.get("type") == "room" and _is_bedroom(str(n.get("label", "")))
        ),
        nodes=len(nodes),
        mode="refine",
    )
    return graph


def _build_apartment_layout(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    bedroom_count: int,
    _improve_lighting: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bedrooms = max(1, min(bedroom_count, 5))
    width = x2 - x1
    height = y2 - y1
    gap = max(4.0, min(width, height) * 0.015)
    inset = max(6.0, min(width, height) * 0.02)

    ix1, iy1 = x1 + inset, y1 + inset
    ix2, iy2 = x2 - inset, y2 - inset
    iw, ih = ix2 - ix1, iy2 - iy1

    split = ix1 + iw * 0.42
    living = _room_node("room_living", "Living", ix1, iy1, split - gap / 2, iy2)

    private_x1 = split + gap / 2
    private_w = ix2 - private_x1
    bath_h = ih * 0.28
    bath = _room_node("room_bath", "Bath", private_x1, iy2 - bath_h, ix2, iy2)

    bed_top = iy1
    bed_bottom = iy2 - bath_h - gap
    bed_h = max(bed_bottom - bed_top, ih * 0.2)
    bed_nodes: list[dict[str, Any]] = []
    for i in range(bedrooms):
        cols = 2 if bedrooms > 1 else 1
        rows = (bedrooms + cols - 1) // cols
        row, col = i // 2, i % 2
        cell_w = (private_w - gap * (cols - 1)) / cols
        cell_h = (bed_h - gap * (rows - 1)) / rows
        bx1 = private_x1 + col * (cell_w + gap)
        by1 = bed_top + row * (cell_h + gap)
        bed_nodes.append(
            _room_node(
                f"room_bedroom_{i + 1}",
                f"Bedroom {i + 1}",
                bx1,
                by1,
                bx1 + cell_w,
                by1 + cell_h,
            )
        )

    rooms = [living, *bed_nodes, bath]
    walls = [
        _wall_node("wall_ext_n", x1, y1, x2, y1),
        _wall_node("wall_ext_s", x1, y2, x2, y2),
        _wall_node("wall_ext_w", x1, y1, x1, y2),
        _wall_node("wall_ext_e", x2, y1, x2, y2),
        _wall_node("wall_split", split, iy1, split, iy2),
        _wall_node("wall_bath", private_x1, iy2 - bath_h - gap / 2, ix2, iy2 - bath_h - gap / 2),
    ]
    mid_y = (iy1 + iy2) / 2
    door_h = max(18.0, ih * 0.08)
    doors = [
        _opening_node(
            "door_0",
            "door",
            "door_0",
            split - gap,
            mid_y - door_h / 2,
            split + gap,
            mid_y + door_h / 2,
        )
    ]
    # Always place façade windows on synthesized apartments (daylight baseline).
    windows: list[dict[str, Any]] = []
    win_t = max(8.0, inset * 0.8)
    windows.append(
        _opening_node(
            "window_living",
            "window",
            "window_living",
            ix1 + iw * 0.08,
            y1,
            ix1 + iw * 0.28,
            y1 + win_t,
        )
    )
    for i, bed in enumerate(bed_nodes):
        bb = _bbox(bed)
        if not bb:
            continue
        windows.append(
            _opening_node(
                f"window_bed_{i + 1}",
                "window",
                f"window_bed_{i + 1}",
                bb["x1"] + (bb["x2"] - bb["x1"]) * 0.2,
                y1,
                bb["x1"] + (bb["x2"] - bb["x1"]) * 0.8,
                y1 + win_t,
            )
        )

    nodes = rooms + walls + doors + windows
    return nodes, _rebuild_edges(nodes)


def apply_design_requirements(
    scene_graph: dict[str, Any],
    requirements: str = "",
    prompt: str = "",
) -> dict[str, Any]:
    parsed = parse_requirements(requirements, prompt)
    return apply_parsed_requirements(scene_graph, parsed)


def apply_parsed_requirements(
    scene_graph: dict[str, Any],
    parsed: DesignRequirements,
) -> dict[str, Any]:
    graph = deepcopy(scene_graph or {})
    nodes = list(graph.get("nodes") or [])
    if not nodes:
        return graph

    needs_layout = bool(
        parsed.bedroom_count
        or parsed.add_bedroom
        or parsed.improve_lighting
        or parsed.open_kitchen
        or parsed.optimize_layout
    )
    if not needs_layout:
        return graph

    rooms = [n for n in nodes if n.get("type") == "room"]
    bedroom_labels = sum(1 for n in rooms if _is_bedroom(str(n.get("label", ""))))
    target_beds = parsed.bedroom_count or (
        bedroom_labels + 1 if parsed.add_bedroom else bedroom_labels
    )
    if target_beds < 1 and parsed.optimize_layout:
        target_beds = max(2, bedroom_labels or 2)
    target_beds = max(1, target_beds)

    # Rich detections (dual-floor / furnished plans): refine in place
    amenity_count = sum(1 for n in nodes if n.get("type") in ("car", "pool", "furniture"))
    if len(rooms) >= 4 or amenity_count > 0 or bedroom_labels >= target_beds:
        return _refine_existing(graph, parsed, target_beds)

    fp = _footprint(nodes)
    if not fp:
        return graph
    x1, y1, x2, y2 = fp
    if x2 - x1 < 40 or y2 - y1 < 40:
        return graph

    amenities = [n for n in nodes if n.get("type") in ("car", "pool", "furniture")]
    new_nodes, new_edges = _build_apartment_layout(
        x1,
        y1,
        x2,
        y2,
        bedroom_count=target_beds,
        _improve_lighting=parsed.improve_lighting or parsed.optimize_layout,
    )
    graph["nodes"] = new_nodes + amenities
    graph["edges"] = new_edges
    meta = dict(graph.get("metadata") or {})
    meta["layout_applied"] = True
    meta["layout_mode"] = "synthesize"
    meta["target_bedrooms"] = target_beds
    graph["metadata"] = meta
    logger.info(
        "layout_requirements_applied",
        bedrooms=target_beds,
        nodes=len(graph["nodes"]),
        edges=len(graph["edges"]),
        mode="synthesize",
    )
    return graph
