"""GNN factory — select architecture from config."""

from __future__ import annotations

import torch.nn as nn

from app.graph.models.gat import GATModel
from app.graph.models.gcn import GCNModel
from app.graph.models.sage import GraphSAGEModel

REGISTRY: dict[str, type[nn.Module]] = {
    "gcn": GCNModel,
    "sage": GraphSAGEModel,
    "graphsage": GraphSAGEModel,
    "gat": GATModel,
}


def build_gnn(
    name: str,
    in_channels: int,
    hidden_dim: int = 64,
    num_layers: int = 3,
    num_classes: int = 5,
    dropout: float = 0.1,
) -> nn.Module:
    key = name.lower().strip()
    if key not in REGISTRY:
        raise ValueError(f"Unknown GNN '{name}'. Choose from: {list(REGISTRY)}")
    return REGISTRY[key](
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
    )
