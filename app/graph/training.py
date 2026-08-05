"""GNN training loop (Lightning-friendly plain PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.loader import DataLoader

from app.core.logging import get_logger
from app.graph.dataset import create_dataloader
from app.graph.evaluation import evaluate_model
from app.graph.loss import MultiTaskGraphLoss
from app.graph.models.factory import build_gnn

logger = get_logger(__name__)


@dataclass
class TrainConfig:
    model_name: str = "gcn"
    in_channels: int = 16
    hidden_dim: int = 64
    num_layers: int = 3
    num_classes: int = 5
    dropout: float = 0.1
    lr: float = 1e-3
    epochs: int = 5
    batch_size: int = 4
    device: str = "cpu"
    dataset_root: str = "./datasets/dummy"
    num_graphs: int = 32
    checkpoint_path: str = ""


def train_gnn(cfg: TrainConfig) -> dict[str, Any]:
    """Train a GNN on the dummy floor-plan dataset."""
    device = cfg.device
    loader = create_dataloader(
        root=cfg.dataset_root,
        num_graphs=cfg.num_graphs,
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    model = build_gnn(
        cfg.model_name,
        in_channels=cfg.in_channels,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = MultiTaskGraphLoss()

    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(cfg.epochs):
        total_loss = 0.0
        steps = 0
        for batch in loader:
            batch = batch.to(device)
            optim.zero_grad()
            out = model(batch.x, batch.edge_index, getattr(batch, "batch", None))
            losses = criterion(out, batch.y)
            losses["loss"].backward()
            optim.step()
            total_loss += float(losses["loss"].item())
            steps += 1
        avg = total_loss / max(steps, 1)
        history.append({"epoch": epoch + 1, "loss": avg})
        logger.info("gnn_epoch", epoch=epoch + 1, loss=avg)

    metrics = evaluate_model(model, loader, device=device, num_classes=cfg.num_classes)

    if cfg.checkpoint_path:
        path = Path(cfg.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": cfg.__dict__}, path)
        logger.info("gnn_checkpoint_saved", path=str(path))

    return {"history": history, "metrics": metrics, "model_name": cfg.model_name}


class GNNInferenceService:
    """Load (or randomly init) a GNN for inference on scene graphs."""

    def __init__(
        self,
        model_name: str = "gcn",
        in_channels: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_classes: int = 5,
        device: str = "cpu",
        checkpoint: str = "",
    ) -> None:
        self.device = device
        self.num_classes = num_classes
        self.model = build_gnn(
            model_name,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_classes=num_classes,
        ).to(device)
        self.model.eval()
        if checkpoint and Path(checkpoint).exists():
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            self.model.load_state_dict(state["model"])
            logger.info("gnn_checkpoint_loaded", path=checkpoint)

    @torch.no_grad()
    def predict(self, data: Any) -> dict[str, Any]:
        data = data.to(self.device)
        out = self.model(data.x, data.edge_index, getattr(data, "batch", None))
        probs = torch.softmax(out["node_logits"], dim=-1)
        preds = probs.argmax(dim=-1)
        node_ids = getattr(data, "node_ids", list(range(data.num_nodes)))
        return {
            "predictions": [
                {
                    "node_id": node_ids[i] if i < len(node_ids) else str(i),
                    "class_id": int(preds[i].item()),
                    "probabilities": probs[i].cpu().tolist(),
                }
                for i in range(preds.size(0))
            ],
            "embeddings_shape": list(out["embeddings"].shape),
        }
