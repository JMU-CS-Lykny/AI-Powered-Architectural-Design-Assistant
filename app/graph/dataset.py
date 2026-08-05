"""Dummy floor-plan graph dataset for GNN training demos."""

from __future__ import annotations

import random
from pathlib import Path

import networkx as nx
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Dataset as PyGDataset
from torch_geometric.loader import DataLoader

from app.graph.pyg_converter import networkx_to_pyg


def synthesize_floorplan_graph(
    num_rooms: int = 4,
    seed: int | None = None,
) -> nx.Graph:
    """Create a synthetic apartment scene graph."""
    rng = random.Random(seed)
    g = nx.Graph()
    labels = ["living", "kitchen", "bedroom", "bathroom", "hallway", "office"]
    for i in range(num_rooms):
        cx, cy = rng.uniform(0, 100), rng.uniform(0, 100)
        w, h = rng.uniform(15, 35), rng.uniform(15, 35)
        g.add_node(
            f"room_{i}",
            type="room",
            label=labels[i % len(labels)],
            confidence=rng.uniform(0.6, 0.99),
            cx=cx,
            cy=cy,
            area=w * h,
            bbox={"x1": cx - w / 2, "y1": cy - h / 2, "x2": cx + w / 2, "y2": cy + h / 2},
        )
    # Doors between sequential rooms
    for i in range(num_rooms - 1):
        door_id = f"door_{i}"
        g.add_node(
            door_id,
            type="door",
            label=door_id,
            confidence=0.8,
            cx=0,
            cy=0,
            area=10,
            bbox={"x1": 0, "y1": 0, "x2": 5, "y2": 5},
        )
        g.add_edge(f"room_{i}", f"room_{i + 1}", relation="connected", weight=1.0)
        g.add_edge(f"room_{i}", door_id, relation="contains", weight=1.0)
        g.add_edge(f"room_{i + 1}", door_id, relation="contains", weight=1.0)

    for i in range(num_rooms):
        for j in range(i + 1, num_rooms):
            if not g.has_edge(f"room_{i}", f"room_{j}"):
                dist = abs(i - j) * 20.0
                g.add_edge(
                    f"room_{i}",
                    f"room_{j}",
                    relation="distance",
                    weight=1.0 / (1 + dist),
                    distance=dist,
                )
    return g


class FloorPlanGraphDataset(PyGDataset):
    """In-memory synthetic dataset."""

    def __init__(self, root: str | Path, num_graphs: int = 64, transform=None) -> None:
        self._num_graphs = num_graphs
        self._data_list: list[Data] = []
        super().__init__(str(root), transform=transform)
        if not self._data_list:
            self._generate()

    @property
    def raw_file_names(self) -> list[str]:
        return []

    @property
    def processed_file_names(self) -> list[str]:
        return [f"graph_{i}.pt" for i in range(self._num_graphs)]

    def len(self) -> int:
        return len(self._data_list) if self._data_list else self._num_graphs

    def get(self, idx: int) -> Data:
        if not self._data_list:
            self._generate()
        return self._data_list[idx]

    def _generate(self) -> None:
        self._data_list = []
        for i in range(self._num_graphs):
            g = synthesize_floorplan_graph(num_rooms=random.randint(3, 6), seed=i)
            data = networkx_to_pyg(g)
            # Dummy room-function labels on room nodes
            labels = []
            for nid in data.node_ids:
                ntype = g.nodes[nid].get("type", "unknown")
                labels.append(0 if ntype != "room" else (hash(g.nodes[nid].get("label", "")) % 5))
            data.y = torch.tensor(labels, dtype=torch.long)
            self._data_list.append(data)

    def process(self) -> None:
        self._generate()
        Path(self.processed_dir).mkdir(parents=True, exist_ok=True)
        for i, data in enumerate(self._data_list):
            torch.save(data, Path(self.processed_dir) / f"graph_{i}.pt")


def create_dataloader(
    root: str | Path = "./datasets/dummy",
    num_graphs: int = 32,
    batch_size: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    ds = FloorPlanGraphDataset(root=root, num_graphs=num_graphs)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)