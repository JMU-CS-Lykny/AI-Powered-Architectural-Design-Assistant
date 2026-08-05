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
        room_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "room"]
        for ocr in ocr_texts:
            bbox = ocr.get("bbox", [0, 0, 0, 0])
            ox = (bbox[0] + bbox[2]) / 2
            oy = (bbox[1] + bbox[3]) / 2
            best, best_d = None, float("inf")
            for nid in room_nodes:
                d = float(np.hypot(g.nodes[nid]["cx"] - ox, g.nodes[nid]["cy"] - oy))
                if d < best_d:
                    best, best_d = nid, d
            if best is not None:
                g.nodes[best]["label"] = ocr.get("text", g.nodes[best]["label"])
                g.nodes[best]["ocr_confidence"] = ocr.get("confidence", 0.0)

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
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
        children = [
            n
            for n, d in g.nodes(data=True)
            if d["type"] in ("door", "window", "wall", "car", "pool", "furniture")
        ]
        for room in rooms:
            rb = g.nodes[room]["bbox"]
            for child in children:
                if (
                    self._contains(rb, g.nodes[child]["bbox"])
                    or self._bbox_distance(rb, g.nodes[child]["bbox"]) < self.connected_threshold
                ):
                    g.add_edge(room, child, relation="contains", weight=1.0)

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
        """Dense distance edges among rooms for GNN message passing."""
        rooms = [n for n, d in g.nodes(data=True) if d["type"] == "room"]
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
        edges = [
            EdgeSchema(
                source=u,
                target=v,
                relation=data.get("relation", "related"),
                weight=float(data.get("weight", 1.0)),
                attributes={k: v_ for k, v_ in data.items() if k not in ("relation", "weight")},
            )
            for u, v, data in g.edges(data=True)
        ]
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
