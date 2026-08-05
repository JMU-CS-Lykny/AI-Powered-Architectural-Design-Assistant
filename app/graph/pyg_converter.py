"""Convert NetworkX scene graphs to PyTorch Geometric Data objects."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

TYPE_TO_ID = {
    "room": 0,
    "door": 1,
    "window": 2,
    "wall": 3,
    "car": 4,
    "pool": 5,
    "furniture": 6,
    "unknown": 7,
}
RELATION_TO_ID = {
    "adjacent": 0,
    "connected": 1,
    "contains": 2,
    "distance": 3,
    "related": 4,
}


def _node_features(data: dict[str, Any], feature_dim: int = 16) -> list[float]:
    type_id = TYPE_TO_ID.get(str(data.get("type", "unknown")), 4)
    feats = [
        float(type_id),
        float(data.get("confidence", 0.0)),
        float(data.get("cx", 0.0)),
        float(data.get("cy", 0.0)),
        float(data.get("area", 0.0)),
        float(data.get("bbox", {}).get("x1", 0.0) if isinstance(data.get("bbox"), dict) else 0.0),
        float(data.get("bbox", {}).get("y1", 0.0) if isinstance(data.get("bbox"), dict) else 0.0),
        float(data.get("bbox", {}).get("x2", 0.0) if isinstance(data.get("bbox"), dict) else 0.0),
        float(data.get("bbox", {}).get("y2", 0.0) if isinstance(data.get("bbox"), dict) else 0.0),
    ]
    # Pad / truncate to fixed dim for GNN batching
    if len(feats) < feature_dim:
        feats.extend([0.0] * (feature_dim - len(feats)))
    return feats[:feature_dim]


def networkx_to_pyg(g: nx.Graph, feature_dim: int = 16) -> Data:
    """Convert NetworkX graph to a PyG `Data` object."""
    if g.number_of_nodes() == 0:
        return Data(
            x=torch.zeros((0, feature_dim), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 2), dtype=torch.float),
            node_ids=[],
        )

    node_ids = list(g.nodes())
    index = {nid: i for i, nid in enumerate(node_ids)}

    x = torch.tensor(
        [_node_features(g.nodes[nid], feature_dim) for nid in node_ids],
        dtype=torch.float,
    )

    src, dst, edge_attrs = [], [], []
    for u, v, data in g.edges(data=True):
        src.extend([index[u], index[v]])
        dst.extend([index[v], index[u]])
        rel = RELATION_TO_ID.get(str(data.get("relation", "related")), 4)
        w = float(data.get("weight", 1.0))
        edge_attrs.extend([[rel, w], [rel, w]])

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float)

    y = torch.tensor(
        [TYPE_TO_ID.get(str(g.nodes[nid].get("type", "unknown")), 4) for nid in node_ids],
        dtype=torch.long,
    )

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        node_ids=node_ids,
        num_nodes=len(node_ids),
    )


def normalize_features(data: Data) -> Data:
    """Simple per-batch feature normalization."""
    if data.x is None or data.x.numel() == 0:
        return data
    x = data.x.clone()
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp_min(1e-6)
    data.x = (x - mean) / std
    return data


def pyg_summary(data: Data) -> dict[str, Any]:
    return {
        "num_nodes": int(data.num_nodes or 0),
        "num_edges": int(data.edge_index.size(1)) if data.edge_index is not None else 0,
        "feature_dim": int(data.x.size(1)) if data.x is not None and data.x.ndim == 2 else 0,
        "has_labels": data.y is not None,
    }