"""FastAPI integration tests."""

from __future__ import annotations

from pathlib import Path


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"


def test_upload_analyze_export_flow(client, sample_floorplan: Path):
    with sample_floorplan.open("rb") as fh:
        up = client.post(
            "/api/v1/upload/image",
            files={"file": ("floorplan.png", fh, "image/png")},
        )
    assert up.status_code == 200
    file_id = up.json()["file_id"]

    analyze = client.post(
        "/api/v1/analyze",
        json={
            "file_id": file_id,
            "requirements": "Improve natural lighting",
            "run_ocr": True,
            "run_gnn": True,
            "run_agents": False,
        },
    )
    assert analyze.status_code == 200
    data = analyze.json()
    assert data["scene_graph"] is not None
    assert len(data["rooms"]) >= 1

    sg = client.get(f"/api/v1/scene-graph?file_id={file_id}")
    assert sg.status_code == 200
    assert sg.json()["nodes"]

    gen = client.post(
        "/api/v1/generate",
        json={
            "file_id": file_id,
            "prompt": "Add another bedroom",
            "requirements": "3 bedrooms, open kitchen, improve natural lighting",
            "use_agents": False,
        },
    )
    assert gen.status_code == 200
    body = gen.json()
    assert "plan" in body
    parsed = body.get("parsed_requirements") or {}
    assert parsed.get("bedroom_count") == 3
    assert parsed.get("open_kitchen") is True
    assert parsed.get("improve_lighting") is True

    exp = client.post(
        "/api/v1/export/svg",
        json={"file_id": file_id, "format": "svg"},
    )
    assert exp.status_code == 200
    assert exp.json()["format"] == "svg"

    dxf = client.post(
        "/api/v1/export/dxf",
        json={"file_id": file_id, "format": "dxf"},
    )
    assert dxf.status_code == 200
