"""Evaluation metrics for GNN node classification."""

from __future__ import annotations

import torch


@torch.no_grad()
def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    if targets.numel() == 0:
        return 0.0
    preds = logits.argmax(dim=-1)
    return float((preds == targets).float().mean().item())


@torch.no_grad()
def macro_f1(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """Simple macro-F1 without sklearn dependency."""
    if targets.numel() == 0:
        return 0.0
    preds = logits.argmax(dim=-1)
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum().item())
        fp = int(((preds == c) & (targets != c)).sum().item())
        fn = int(((preds != c) & (targets == c)).sum().item())
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1s.append(2 * prec * rec / (prec + rec + 1e-8))
    return float(sum(f1s) / max(len(f1s), 1))


def classification_report(
    logits: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> dict[str, float]:
    return {
        "accuracy": accuracy(logits, targets),
        "macro_f1": macro_f1(logits, targets, num_classes),
    }
