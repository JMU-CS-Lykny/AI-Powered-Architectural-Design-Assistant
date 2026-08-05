"""Async analysis tasks."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from app.pipelines.analyze import AnalyzePipeline
from app.workers.celery_app import celery


@celery.task(name="analyze_floorplan")
def analyze_floorplan_task(
    file_id: str,
    image_path: str,
    requirements: str = "",
    run_agents: bool = False,
) -> dict[str, Any]:
    pipeline = AnalyzePipeline()
    result = asyncio.run(
        pipeline.run(
            file_id=file_id,
            image_path=Path(image_path),
            requirements=requirements,
            run_agents=run_agents,
        )
    )
    return result.model_dump()
