#!/usr/bin/env python3
"""Local smoke test for the analyze pipeline without Docker."""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np

from app.pipelines.analyze import AnalyzePipeline


async def main() -> None:
    out = Path("./storage/uploads")
    out.mkdir(parents=True, exist_ok=True)
    img = np.ones((400, 600, 3), dtype=np.uint8) * 240
    cv2.rectangle(img, (40, 40), (280, 200), (200, 200, 200), -1)
    cv2.rectangle(img, (300, 40), (560, 360), (180, 180, 180), -1)
    path = out / "smoke.png"
    cv2.imwrite(str(path), img)

    pipeline = AnalyzePipeline()
    result = await pipeline.run(
        file_id="smoke",
        image_path=path,
        requirements="Optimize this floor plan",
        run_agents=False,
    )
    print("rooms", len(result.rooms))
    print("walls", len(result.walls))
    print("nodes", len((result.scene_graph or {}).get("nodes", [])))
    print("messages", result.messages)


if __name__ == "__main__":
    asyncio.run(main())