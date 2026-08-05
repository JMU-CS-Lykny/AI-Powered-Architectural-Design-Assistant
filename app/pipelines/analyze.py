"""Configurable analyze pipeline orchestrating vision → graph → GNN → agents."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.agents.workflow import AgentWorkflow
from app.core.config import get_settings
from app.core.logging import get_logger
from app.geometry.engine import GeometryEngine
from app.graph.builder import SceneGraphBuilder
from app.graph.pyg_converter import networkx_to_pyg
from app.graph.training import GNNInferenceService
from app.schemas.common import BoundingBox, Detection, JobStatus
from app.schemas.upload import AnalyzeResponse
from app.vision.factory import VisionFactory

logger = get_logger(__name__)


def _detections_from_scene_graph(
    scene_graph: dict[str, Any] | None, node_type: str
) -> list[Detection]:
    """Rebuild detection list from scene-graph nodes (agent-state fallback)."""
    if not scene_graph:
        return []
    out: list[Detection] = []
    for node in scene_graph.get("nodes", []):
        if node.get("type") != node_type:
            continue
        bbox = (node.get("geometry") or {}).get("bbox") or {}
        if not bbox or "x1" not in bbox:
            continue
        feats = node.get("features") or {}
        out.append(
            Detection(
                label=str(node.get("label") or node_type),
                confidence=float(feats.get("confidence", 0.5) or 0.5),
                bbox=BoundingBox(
                    x1=float(bbox["x1"]),
                    y1=float(bbox["y1"]),
                    x2=float(bbox["x2"]),
                    y2=float(bbox["y2"]),
                ),
                attributes={"source": "scene_graph"},
            )
        )
    return out


def _as_detections(items: list[dict[str, Any]] | None) -> list[Detection]:
    if not items:
        return []
    out: list[Detection] = []
    for item in items:
        try:
            out.append(Detection(**item) if isinstance(item, dict) else item)
        except Exception:  # noqa: BLE001
            continue
    return out


class AnalyzePipeline:
    """Stage-configurable analysis pipeline."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.vision = VisionFactory.create(self.settings)
        self.builder = SceneGraphBuilder()
        self.geometry = GeometryEngine()
        self.agents = AgentWorkflow()
        self.gnn = GNNInferenceService(
            model_name=self.settings.gnn_model,
            hidden_dim=self.settings.gnn_hidden_dim,
            num_layers=self.settings.gnn_num_layers,
            device=self.settings.device,
            checkpoint=self.settings.gnn_checkpoint,
        )

    def _load_image(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {path}")
        return image

    def _run_amenity_detectors(self, image: np.ndarray, ocr_texts: list[dict[str, Any]]):
        self.vision.car.set_ocr_texts(ocr_texts)
        self.vision.pool.set_ocr_texts(ocr_texts)
        self.vision.furniture.set_ocr_texts(ocr_texts)
        cars = self.vision.car(image)
        pools = self.vision.pool(image)
        furniture = self.vision.furniture(image)
        return cars, pools, furniture

    async def run(
        self,
        file_id: str,
        image_path: Path,
        requirements: str = "",
        run_ocr: bool = True,
        run_gnn: bool = True,
        run_agents: bool = False,
    ) -> AnalyzeResponse:
        job_id = str(uuid.uuid4())
        messages: list[str] = []

        if run_agents:
            state = await self.agents.run(
                {
                    "file_id": file_id,
                    "image_path": str(image_path),
                    "requirements": requirements,
                    "prompt": requirements or "Optimize this floor plan",
                }
            )
            scene_graph = state.get("scene_graph")
            rooms = _as_detections(state.get("rooms")) or _detections_from_scene_graph(
                scene_graph, "room"
            )
            walls = _as_detections(state.get("walls")) or _detections_from_scene_graph(
                scene_graph, "wall"
            )
            doors = _as_detections(state.get("doors")) or _detections_from_scene_graph(
                scene_graph, "door"
            )
            windows = _as_detections(state.get("windows")) or _detections_from_scene_graph(
                scene_graph, "window"
            )
            cars = _as_detections(state.get("cars")) or _detections_from_scene_graph(
                scene_graph, "car"
            )
            pools = _as_detections(state.get("pools")) or _detections_from_scene_graph(
                scene_graph, "pool"
            )
            furniture = _as_detections(state.get("furniture")) or _detections_from_scene_graph(
                scene_graph, "furniture"
            )
            logger.info(
                "analyze_agent_counts",
                cars=len(cars),
                pools=len(pools),
                furniture=len(furniture),
            )
            return AnalyzeResponse(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                file_id=file_id,
                rooms=rooms,
                walls=walls,
                doors=doors,
                windows=windows,
                cars=cars,
                pools=pools,
                furniture=furniture,
                ocr_texts=state.get("ocr_texts") or [],
                scene_graph=scene_graph,
                gnn_predictions=state.get("gnn_predictions"),
                agent_trace=state.get("trace") or [],
                messages=state.get("messages") or [],
            )

        image = self._load_image(image_path)
        rooms = self.vision.room(image)
        walls = self.vision.wall(image)
        doors = self.vision.door(image)
        windows = self.vision.window(image)
        messages.append("Vision detections complete.")

        ocr_texts: list[dict[str, Any]] = []
        if run_ocr:
            ocr_texts = self.vision.ocr(image)
            messages.append(f"OCR extracted {len(ocr_texts)} labels.")

        cars, pools, furniture = self._run_amenity_detectors(image, ocr_texts)
        messages.append(
            f"Amenities: cars={len(cars)}, pools={len(pools)}, furniture={len(furniture)}."
        )

        g, schema = self.builder.build(
            rooms=rooms,
            walls=walls,
            doors=doors,
            windows=windows,
            ocr_texts=ocr_texts,
            file_id=file_id,
            cars=cars,
            pools=pools,
            furniture=furniture,
        )
        messages.append("Scene graph constructed.")

        gnn_predictions = None
        if run_gnn:
            pyg = networkx_to_pyg(g)
            gnn_predictions = self.gnn.predict(pyg)
            messages.append("GNN inference complete.")

        return AnalyzeResponse(
            job_id=job_id,
            status=JobStatus.COMPLETED,
            file_id=file_id,
            rooms=rooms,
            walls=walls,
            doors=doors,
            windows=windows,
            cars=cars,
            pools=pools,
            furniture=furniture,
            ocr_texts=ocr_texts,
            scene_graph=schema.model_dump(),
            gnn_predictions=gnn_predictions,
            agent_trace=[],
            messages=messages,
        )
