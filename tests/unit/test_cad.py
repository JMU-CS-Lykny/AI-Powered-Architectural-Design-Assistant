"""DXF parser / exporter tests."""

from __future__ import annotations

from pathlib import Path

import ezdxf

from app.cad.dxf_export import DXFExporter
from app.cad.dxf_parser import DXFParser


def test_dxf_roundtrip(tmp_path: Path):
    doc = ezdxf.new()
    doc.layers.add("A-WALL")
    doc.layers.add("A-DOOR")
    msp = doc.modelspace()
    msp.add_line((0, 0), (100, 0), dxfattribs={"layer": "A-WALL"})
    msp.add_line((100, 0), (100, 80), dxfattribs={"layer": "A-WALL"})
    msp.add_circle((50, 0), 5, dxfattribs={"layer": "A-DOOR"})
    src = tmp_path / "sample.dxf"
    doc.saveas(str(src))

    parser = DXFParser()
    entities = parser.extract(src)
    assert len(entities["walls"]) >= 1
    graph = parser.to_scene_graph(src, file_id="cad1")
    assert graph["nodes"]

    out = tmp_path / "out.dxf"
    DXFExporter().export(graph, out)
    assert out.exists()