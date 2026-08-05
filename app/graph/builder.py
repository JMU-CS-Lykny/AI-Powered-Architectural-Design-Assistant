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
    "passage",
    "corridor",
    "study",
    "void",
    "wardrobe",
    "stair",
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

    def _attach_ocr_labels(self, g: nx.Graph, ocr_texts: list[dict[str, Any]]) -> None:
        """Attach room-name OCR to containing rooms (skip furniture/car tokens)."""
        room_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "room"]
        for ocr in ocr_texts:
            text = str(ocr.get("text", "")).strip()
            lower = text.lower()
            if not text or not any(v in lower for v in ROOM_OCR_VOCAB):
                continue
            # Skip pure amenity words that are not rooms
            if lower in {"sofa", "couch", "bed", "car", "table", "chair", "tv"}:
                continue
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
                max_d = max(rb["x2"] - rb["x1"], rb["y2"] - rb["y1"]) * 0.75
                if not inside and d > max_d:
                    continue
                if score < best_d:
                    best, best_d = nid, score
            if best is None:
                continue
            prev = str(g.nodes[best].get("label", ""))
            prev_conf = float(g.nodes[best].get("ocr_confidence", 0) or 0)
            new_conf = float(ocr.get("confidence", 0) or 0)
            # Prefer bedroom/kitchen/living over generic passage when already labeled
            priority = ("bedroom", "kitchen", "living", "lounge", "dining", "toilet", "parking")
            prev_pri = next((i for i, p in enumerate(priority) if p in prev.lower()), 99)
            new_pri = next((i for i, p in enumerate(priority) if p in lower), 99)
            if prev_pri < new_pri and prev_conf >= 0.5:
                continue
            if new_conf + 0.05 < prev_conf and prev_pri <= new_pri:
                continue
            g.nodes[best]["label"] = text.title() if text.isupper() else text
            g.nodes[best]["ocr_confidence"] = new_conf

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
