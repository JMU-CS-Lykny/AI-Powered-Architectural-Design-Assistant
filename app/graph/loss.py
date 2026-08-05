"""Loss functions for GNN training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeClassificationLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)


class MultiTaskGraphLoss(nn.Module):
    """Combine node classification + optional graph-level loss."""

    def __init__(self, node_weight: float = 1.0, graph_weight: float = 0.2) -> None:
        super().__init__()
        self.node_weight = node_weight
        self.graph_weight = graph_weight
        self.node_loss = NodeClassificationLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        node_targets: torch.Tensor,
        graph_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        nloss = self.node_loss(outputs["node_logits"], node_targets)
        total = self.node_weight * nloss
        gloss = torch.tensor(0.0, device=nloss.device)
        if graph_targets is not None and "graph_logits" in outputs:
            gloss = F.cross_entropy(outputs["graph_logits"], graph_targets)
            total = total + self.graph_weight * gloss
        return {"loss": total, "node_loss": nloss, "graph_loss": gloss}
