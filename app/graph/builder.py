"""Build NetworkX scene graphs from vision detections."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from app.core.logging import get_logger
from app.schemas.common import Detection
from app.schemas.scene_graph import EdgeSchema, NodeSchema, SceneGraphResponse

logger = get_logger(__name__)

NODE_TYPES = ("room", "door", "window", "wall", "car", "pool", "furniture")

# Only these OCR tokens may rename room nodes (never sofa/bed/car props).
ROOM_OCR_VOCAB = (
    "bedroom",
    "living",
    "lounge",
    "kitchen",
    "dining",
    "toilet",
    "bath",
    "bathroom",
    "wash",
    "utility",
    "lobby",
    "parking",
    "garage",
    "balcony",
    "garden",
    "porch",
    "passage",
    "corridor",
    "hallway",
    "study",
    "void",
    "wardrobe",
    "dressing",
    "laundry",
    "pantry",
    "foyer",
    "entry",
    "mudroom",
    "closet",
    "office",
    "stair",
    "under stairs",
)

# Amenity / opening words that must not create room nodes
_NON_ROOM_OCR = frozenset(
    {
        "sofa",
        "couch",
        "bed",
        "car",
        "table",
        "chair",
        "tv",
        "door",
        "window",
        "entrance",
        "portal",
    }
)


class SceneGraphBuilder:
    """Convert detections → typed scene graph with spatial relations."""

    def __init__(
        self,
        adjacency_threshold: float = 50.0,
        connected_threshold: float = 30.0,
    ) -> None:
        self.adjacency_threshold = adjacency_threshold
        self.connected_threshold = connected_threshold

    def build(
        self,
        rooms: list[Detection],
        walls: list[Detection],
        doors: list[Detection],
        windows: list[Detection],
        ocr_texts: list[dict[str, Any]] | None = None,
        file_id: str = "",
        cars: list[Detection] | None = None,
        pools: list[Detection] | None = None,
        furniture: list[Detection] | None = None,
    ) -> tuple[nx.Graph, SceneGraphResponse]:
        g = nx.Graph()
        ocr_texts = ocr_texts or []

        self._add_nodes(g, rooms, "room")
        self._add_nodes(g, walls, "wall")
        self._add_nodes(g, doors, "door")
        self._add_nodes(g, windows, "window")
        self._add_nodes(g, cars or [], "car")
        self._add_nodes(g, pools or [], "pool")
        self._add_nodes(g, furniture or [], "furniture")
        self._attach_ocr_labels(g, ocr_texts)
        self._seed_rooms_from_ocr(g, ocr_texts)

        self._add_contains_edges(g)
        self._add_adjacent_edges(g)
        self._add_connected_edges(g)
        self._add_distance_edges(g)

        response = self.to_schema(g, file_id=file_id)
        logger.info(
            "scene_graph_built",
            nodes=g.number_of_nodes(),
            edges=g.number_of_edges(),
        )
        return g, response

    def _add_nodes(self, g: nx.Graph, detections: list[Detection], node_type: str) -> None:
        for i, det in enumerate(detections):
            node_id = f"{node_type}_{i}"
            g.add_node(
                node_id,
                type=node_type,
                label=det.label,
                confidence=det.confidence,
                bbox=det.bbox.model_dump(),
                polygon=det.polygon,
                attributes=det.attributes,
                cx=det.bbox.cx,
                cy=det.bbox.cy,
                area=det.bbox.width * det.bbox.height,
            )

    def _is_room_ocr(self, text: str) -> bool:
        lower = text.strip().lower()
        if not lower or lower in _NON_ROOM_OCR:
            return False
        return any(v in lower for v in ROOM_OCR_VOCAB)

    def _attach_ocr_labels(self, g: nx.Graph, ocr_texts: list[dict[str, Any]]) -> None:
        """Attach room-name OCR to containing rooms (skip furniture/car tokens)."""
        room_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "room"]
        for ocr in ocr_texts:
            text = str(ocr.get("text", "")).strip()
            if not self._is_room_ocr(text):
                continue
            lower = text.lower()
            bbox = ocr.get("bbox", [0, 0, 0, 0])
            if len(bbox) < 4:
                continue
            ox = (bbox[0] + bbox[2]) / 2
            oy = (bbox[1] + bbox[3]) / 2
            best, best_d = None, float("inf")
            for nid in room_nodes:
                rb = g.nodes[nid]["bbox"]
                inside = rb["x1"] <= ox <= rb["x2"] and rb["y1"] <= oy <= rb["y2"]
                d = float(np.hypot(g.nodes[nid]["cx"] - ox, g.nodes[nid]["cy"] - oy))
                score = d * (0.25 if inside else 1.0)
                max_d = max(rb["x2"] - rb["x1"], rb["y2"] - rb["y1"]) * 0.85
                if not inside and d > max_d:
                    continue
                if score < best_d:
                    best, best_d = nid, score
            if best is None:
                continue
            prev = str(g.nodes[best].get("label", ""))
            prev_conf = float(g.nodes[best].get("ocr_confidence", 0) or 0)
            new_conf = float(ocr.get("confidence", 0) or 0)
            priority = (
                "bedroom",
                "kitchen",
                "living",
                "lounge",
                "dining",
                "toilet",
                "bathroom",
                "parking",
                "porch",
                "laundry",
                "dressing",
            )
            prev_pri = next((i for i, p in enumerate(priority) if p in prev.lower()), 99)
            new_pri = next((i for i, p in enumerate(priority) if p in lower), 99)
            if prev_pri < new_pri and prev_conf >= 0.5:
                continue
            if new_conf + 0.05 < prev_conf and prev_pri <= new_pri:
                continue
            g.nodes[best]["label"] = text.title() if text.isupper() else text
            g.nodes[best]["ocr_confidence"] = new_conf

    @staticmethod
    def _label_used(lower: str, used_labels: set[str]) -> bool:
        """True if this room name (or close variant) is already on the graph."""
        for used in used_labels:
            if lower == used:
                return True
            if len(lower) >= 4 and len(used) >= 4 and (lower in used or used in lower):
                return True
        return False

    def _seed_rooms_from_ocr(self, g: nx.Graph, ocr_texts: list[dict[str, Any]]) -> None:
        """Create room nodes for OCR labels missing from geometry (open-plan safe)."""
        room_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "room"]
        used_labels: set[str] = set()
        for nid in room_nodes:
            used_labels.add(str(g.nodes[nid].get("label", "")).strip().lower())

        idx = 0
        for ocr in ocr_texts:
            text = str(ocr.get("text", "")).strip()
            if not self._is_room_ocr(text):
                continue
            lower = text.lower()
            if self._label_used(lower, used_labels):
                continue
            bbox = ocr.get("bbox") or [0, 0, 0, 0]
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = map(float, bbox[:4])
            ox, oy = (x1 + x2) / 2, (y1 + y2) / 2

            covering = None
            for nid in room_nodes:
                rb = g.nodes[nid]["bbox"]
                if rb["x1"] <= ox <= rb["x2"] and rb["y1"] <= oy <= rb["y2"]:
                    covering = nid
                    break
            if covering is not None:
                cover_label = str(g.nodes[covering].get("label", "")).strip().lower()
                # Generic geometry room → rename instead of stacking duplicates
                if cover_label.startswith("room_") or cover_label.startswith("space"):
                    g.nodes[covering]["label"] = text.title() if text.isupper() else text
                    g.nodes[covering]["ocr_confidence"] = float(ocr.get("confidence", 0.8) or 0.8)
                    used_labels.add(lower)
                    used_labels.add(cover_label)
                    continue
                # Named open-plan host already has a different identity → still seed
                # (toilet / dining / porch often sit inside a larger living volume)

            pad_x = max((x2 - x1) * 2.8, 36.0)
            pad_y = max((y2 - y1) * 3.2, 40.0)
            rx1, ry1 = ox - pad_x, oy - pad_y
            rx2, ry2 = ox + pad_x, oy + pad_y
            node_id = f"room_ocr_{idx}"
            idx += 1
            label = text.title() if text.isupper() else text
            g.add_node(
                node_id,
                type="room",
                label=label,
                confidence=float(ocr.get("confidence", 0.8) or 0.8),
                bbox={"x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2},
                polygon=[[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]],
                attributes={"source": "ocr_seed"},
                cx=ox,
                cy=oy,
                area=(rx2 - rx1) * (ry2 - ry1),
                ocr_confidence=float(ocr.get("confidence", 0.8) or 0.8),
            )
            room_nodes.append(node_id)
            used_labels.add(lower)

    def _bbox_distance(self, a: dict[str, Any], b: dict[str, Any]) -> float:
        ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
        bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
        dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
        dy = max(0.0, max(ay1 - by2, by1 - ay2))
        return float(np.hypot(dx, dy))

    def _contains(self, outer: dict[str, Any], inner: dict[str, Any]) -> bool:
        return (
            outer["x1"] <= inner["x1"]
            and outer["y1"] <= inner["y1"]
            and outer["x2"] >= inner["x2"]
            and outer["y2"] >= inner["y2"]
        )

    def _add_contains_edges(self, g: nx.Graph) -> None:
        """Room contains openings/amenities. Walls are never containers."""
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
        children = [
            n
            for n, d in g.nodes(data=True)
            if d["type"] in ("door", "window", "car", "pool", "furniture")
        ]
        for room in rooms:
            rb = g.nodes[room]["bbox"]
            for child in children:
                cb = g.nodes[child]["bbox"]
                # Strict containment, or very near for openings on the room boundary
                near = self._bbox_distance(rb, cb) < self.connected_threshold
                child_type = g.nodes[child]["type"]
                if self._contains(rb, cb) or (near and child_type in ("door", "window")):
                    # Store directed semantics even on undirected graph
                    g.add_edge(
                        room,
                        child,
                        relation="contains",
                        weight=1.0,
                        container=room,
                        contained=child,
                    )

    def _add_adjacent_edges(self, g: nx.Graph) -> None:
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
        for i, a in enumerate(rooms):
            for b in rooms[i + 1 :]:
                dist = self._bbox_distance(g.nodes[a]["bbox"], g.nodes[b]["bbox"])
                if dist <= self.adjacency_threshold:
                    g.add_edge(a, b, relation="adjacent", weight=1.0 / (1.0 + dist))

    def _add_connected_edges(self, g: nx.Graph) -> None:
        """Rooms sharing a door are 'connected'."""
        doors = [n for n, d in g.nodes(data=True) if d["type"] == "door"]
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
        for door in doors:
            nearby = []
            for room in rooms:
                dist = self._bbox_distance(g.nodes[door]["bbox"], g.nodes[room]["bbox"])
                if dist <= self.connected_threshold * 2:
                    nearby.append((room, dist))
            nearby.sort(key=lambda x: x[1])
            if len(nearby) >= 2:
                r1, r2 = nearby[0][0], nearby[1][0]
                g.add_edge(r1, r2, relation="connected", weight=1.0, via=door)
            for room, dist in nearby[:2]:
                g.add_edge(door, room, relation="connected", weight=1.0 / (1.0 + dist))

    def _add_distance_edges(self, g: nx.Graph) -> None:
        """Sparse distance edges among nearby rooms for GNN message passing."""
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
        max_dist = self.adjacency_threshold * 4
        for i, a in enumerate(rooms):
            for b in rooms[i + 1 :]:
                if g.has_edge(a, b):
                    continue
                dist = float(
                    np.hypot(
                        g.nodes[a]["cx"] - g.nodes[b]["cx"],
                        g.nodes[a]["cy"] - g.nodes[b]["cy"],
                    )
                )
                if dist > max_dist:
                    continue
                g.add_edge(a, b, relation="distance", weight=1.0 / (1.0 + dist), distance=dist)

    def to_schema(self, g: nx.Graph, file_id: str = "") -> SceneGraphResponse:
        nodes = [
            NodeSchema(
                id=nid,
                type=data.get("type", "unknown"),
                label=data.get("label", nid),
                features={
                    "confidence": data.get("confidence", 0.0),
                    "area": data.get("area", 0.0),
                    "cx": data.get("cx", 0.0),
                    "cy": data.get("cy", 0.0),
                },
                geometry={"bbox": data.get("bbox", {}), "polygon": data.get("polygon")},
            )
            for nid, data in g.nodes(data=True)
        ]
        edges: list[EdgeSchema] = []
        for u, v, data in g.edges(data=True):
            relation = data.get("relation", "related")
            source, target = u, v
            # Normalize contains direction: container -> contained
            if relation == "contains":
                container = data.get("container")
                contained = data.get("contained")
                if container and contained:
                    source, target = container, contained
                else:
                    # Fallback: room should be source
                    ut, vt = g.nodes[u].get("type"), g.nodes[v].get("type")
                    if vt == "room" and ut != "room":
                        source, target = v, u
            edges.append(
                EdgeSchema(
                    source=source,
                    target=target,
                    relation=relation,
                    weight=float(data.get("weight", 1.0)),
                    attributes={
                        k: v_
                        for k, v_ in data.items()
                        if k not in ("relation", "weight", "container", "contained")
                    },
                )
            )
        return SceneGraphResponse(
            file_id=file_id,
            nodes=nodes,
            edges=edges,
            metadata={"builder": self.__class__.__name__},
            networkx_stats={
                "num_nodes": g.number_of_nodes(),
                "num_edges": g.number_of_edges(),
                "density": float(nx.density(g)) if g.number_of_nodes() else 0.0,
            },
        )

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> nx.Graph:
        """Rebuild NetworkX graph from serialized scene graph dict."""
        g = nx.Graph()
        for node in payload.get("nodes", []):
            g.add_node(
                node["id"],
                type=node.get("type", "unknown"),
                label=node.get("label", node["id"]),
                **node.get("features", {}),
                bbox=node.get("geometry", {}).get("bbox", {}),
                polygon=node.get("geometry", {}).get("polygon"),
            )
        for edge in payload.get("edges", []):
            g.add_edge(
                edge["source"],
                edge["target"],
                relation=edge.get("relation", "related"),
                weight=edge.get("weight", 1.0),
                **edge.get("attributes", {}),
            )
        return g
