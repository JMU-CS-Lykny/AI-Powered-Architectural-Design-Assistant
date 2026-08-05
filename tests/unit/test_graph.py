"""Scene graph and GNN tests."""

from __future__ import annotations

from app.graph.builder import SceneGraphBuilder
from app.graph.dataset import synthesize_floorplan_graph
from app.graph.models.factory import build_gnn
from app.graph.pyg_converter import networkx_to_pyg, pyg_summary
from app.schemas.common import BoundingBox, Detection


def _det(label: str, x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(
        label=label,
        confidence=0.9,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    )


def test_scene_graph_builder():
    builder = SceneGraphBuilder(adjacency_threshold=80)
    g, schema = builder.build(
        rooms=[_det("living", 0, 0, 50, 50), _det("kitchen", 55, 0, 100, 50)],
        walls=[_det("wall_0", 50, 0, 55, 50)],
        doors=[_det("door_0", 48, 20, 57, 30)],
        windows=[_det("win_0", 0, 0, 10, 8)],
        file_id="t1",
    )
    assert g.number_of_nodes() >= 4
    assert schema.networkx_stats["num_nodes"] == g.number_of_nodes()
    assert any(e.relation for e in schema.edges)
    contains = [e for e in schema.edges if e.relation == "contains"]
    assert contains, "expected room→opening contains edges"
    for edge in contains:
        src = next(n for n in schema.nodes if n.id == edge.source)
        assert src.type == "room"


def test_networkx_to_pyg():
    g = synthesize_floorplan_graph(num_rooms=3, seed=1)
    data = networkx_to_pyg(g)
    summary = pyg_summary(data)
    assert summary["num_nodes"] > 0
    assert data.x is not None
    assert data.x.shape[1] == 16


def test_gnn_forward():
    import torch

    g = synthesize_floorplan_graph(num_rooms=4, seed=2)
    data = networkx_to_pyg(g)
    for name in ("gcn", "sage", "gat"):
        model = build_gnn(name, in_channels=16, hidden_dim=32, num_layers=2, num_classes=5)
        out = model(data.x, data.edge_index)
        assert out["node_logits"].shape[0] == data.num_nodes
        assert torch.isfinite(out["node_logits"]).all()
