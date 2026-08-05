"""GNN evaluation helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch_geometric.loader import DataLoader

from app.graph.metrics import classification_report


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cpu",
    num_classes: int = 5,
) -> dict[str, Any]:
    model.eval()
    model.to(device)
    all_logits, all_targets = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, getattr(batch, "batch", None))
        all_logits.append(out["node_logits"].cpu())
        all_targets.append(batch.y.cpu())
    if not all_logits:
        return {"accuracy": 0.0, "macro_f1": 0.0, "num_batches": 0}
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    report = classification_report(logits, targets, num_classes=num_classes)
    report["num_batches"] = len(loader)
    return report
