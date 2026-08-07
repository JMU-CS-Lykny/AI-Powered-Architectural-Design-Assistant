"""Tools exposed to each agent (callable functions)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.cad.dxf_export import DXFExporter
from app.cad.dxf_parser import DXFParser
from app.core.config import get_settings
from app.geometry.engine import GeometryEngine
from app.geometry.svg_export import SVGExporter
from app.graph.builder import SceneGraphBuilder
from app.graph.pyg_converter import networkx_to_pyg, pyg_summary
from app.graph.training import GNNInferenceService
from app.llm.reasoning import FloorPlanReasoner
from app.vision.factory import VisionFactory


def tool_run_vision(image_path: str) -> dict[str, Any]:
    """Vision Agent tool: detect rooms/walls/doors/windows/amenities + OCR."""
    image = cv2.imread(image_path)
    if image is None:
        image = np.ones((400, 600, 3), dtype=np.uint8) * 240
        cv2.rectangle(image, (40, 40), (280, 200), (200, 200, 200), -1)
        cv2.rectangle(image, (300, 40), (560, 200), (180, 180, 180), -1)
        cv2.rectangle(image, (40, 220), (280, 360), (190, 190, 190), -1)
        cv2.rectangle(image, (300, 220), (560, 360), (170, 170, 170), -1)

    vision = VisionFactory.create()
    # OCR first so door/car/furniture detectors can use labels
    ocr = vision.ocr(image)
    vision.door.set_ocr_texts(ocr)
    vision.car.set_ocr_texts(ocr)
    vision.pool.set_ocr_texts(ocr)
    vision.furniture.set_ocr_texts(ocr)

    rooms = [d.model_dump() for d in vision.room(image)]
    walls = [d.model_dump() for d in vision.wall(image)]
    doors = [d.model_dump() for d in vision.door(image)]
    windows = [d.model_dump() for d in vision.window(image)]
    cars = [d.model_dump() for d in vision.car(image)]
    pools = [d.model_dump() for d in vision.pool(image)]
    furniture = [d.model_dump() for d in vision.furniture(image)]
    return {
        "rooms": rooms,
        "walls": walls,
        "doors": doors,
        "windows": windows,
        "cars": cars,
        "pools": pools,
        "furniture": furniture,
        "ocr_texts": ocr,
    }


def tool_build_graph(
    rooms: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    doors: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    ocr_texts: list[dict[str, Any]],
    file_id: str = "",
    cars: list[dict[str, Any]] | None = None,
    pools: list[dict[str, Any]] | None = None,
    furniture: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Graph Agent tool."""
    from app.schemas.common import BoundingBox, Detection

    def to_det(items: list[dict[str, Any]]) -> list[Detection]:
        out = []
        for item in items:
            bbox = item["bbox"]
            out.append(
                Detection(
                    label=item["label"],
                    confidence=item["confidence"],
                    bbox=BoundingBox(**bbox),
                    polygon=item.get("polygon"),
                    attributes=item.get("attributes", {}),
                )
            )
        return out

    builder = SceneGraphBuilder()
    g, schema = builder.build(
        rooms=to_det(rooms),
        walls=to_det(walls),
        doors=to_det(doors),
        windows=to_det(windows),
        ocr_texts=ocr_texts,
        file_id=file_id,
        cars=to_det(cars or []),
        pools=to_det(pools or []),
        furniture=to_det(furniture or []),
    )
    pyg = networkx_to_pyg(g)
    settings = get_settings()
    gnn = GNNInferenceService(
        model_name=settings.gnn_model,
        hidden_dim=settings.gnn_hidden_dim,
        num_layers=settings.gnn_num_layers,
        device=settings.device,
        checkpoint=settings.gnn_checkpoint,
    )
    preds = gnn.predict(pyg)
    return {
        "scene_graph": schema.model_dump(),
        "gnn_predictions": preds,
        "pyg_summary": pyg_summary(pyg),
    }


async def tool_plan(
    prompt: str, scene_graph: dict[str, Any], requirements: str = ""
) -> dict[str, Any]:
    """Planner Agent tool."""
    reasoner = FloorPlanReasoner()
    return await reasoner.reason(prompt, scene_graph=scene_graph, requirements=requirements)


def tool_geometry(scene_graph: dict[str, Any]) -> dict[str, Any]:
    """Geometry Agent tool."""
    engine = GeometryEngine()
    report = engine.analyze_scene_graph(scene_graph)
    report["suggestions"] = engine.optimize_suggestions(report)
    return report


def tool_validate(geometry_report: dict[str, Any]) -> dict[str, Any]:
    """Validation Agent tool."""
    return {
        "is_valid": bool(geometry_report.get("is_valid_layout")),
        "overlaps": geometry_report.get("overlaps", []),
        "suggestions": geometry_report.get("suggestions", []),
        "room_count": geometry_report.get("room_count", 0),
    }


def tool_export(
    scene_graph: dict[str, Any],
    file_id: str,
    image_path: str | None = None,
) -> dict[str, str]:
    """Export Agent tool."""
    settings = get_settings()
    svg_path = settings.export_dir / f"{file_id}.svg"
    dxf_path = settings.export_dir / f"{file_id}.dxf"
    # Prefer explicit path, else resolve upload by file_id for plan underlay
    resolved_image = image_path
    if not resolved_image and file_id and file_id != "export":
        matches = list(settings.upload_dir.glob(f"{file_id}.*"))
        if matches:
            resolved_image = str(matches[0])
    SVGExporter().export(scene_graph, svg_path, image_path=resolved_image)
    DXFExporter().export(scene_graph, dxf_path)
    return {"svg": str(svg_path), "dxf": str(dxf_path)}


def tool_parse_dxf(dxf_path: str, file_id: str = "") -> dict[str, Any]:
    parser = DXFParser()
    return {"scene_graph": parser.to_scene_graph(Path(dxf_path), file_id=file_id)}


AGENT_TOOLS: dict[str, Callable[..., Any]] = {
    "run_vision": tool_run_vision,
    "build_graph": tool_build_graph,
    "plan": tool_plan,
    "geometry": tool_geometry,
    "validate": tool_validate,
    "export": tool_export,
    "parse_dxf": tool_parse_dxf,
}
