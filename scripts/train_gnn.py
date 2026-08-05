#!/usr/bin/env python3
"""Train a GNN on the synthetic floor-plan graph dataset."""

from __future__ import annotations

import argparse

from app.graph.training import TrainConfig, train_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train floor-plan GNN")
    parser.add_argument("--model", default="gcn", choices=["gcn", "sage", "gat"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default="./storage/models/gnn.pt")
    args = parser.parse_args()

    result = train_gnn(
        TrainConfig(
            model_name=args.model,
            epochs=args.epochs,
            device=args.device,
            checkpoint_path=args.checkpoint,
        )
    )
    print(result)


if __name__ == "__main__":
    main()