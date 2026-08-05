"""PaddleOCR backend — optional; falls back to MockOCR if unavailable."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.logging import get_logger
from app.vision.base import BaseOCR
from app.vision.ocr.mock_ocr import MockOCR

logger = get_logger(__name__)


class PaddleOCRBackend(BaseOCR):
    """Thin wrapper around PaddleOCR with graceful degradation."""

    def __init__(self, model_name: str, languages: list[str] | None = None) -> None:
        super().__init__(model_name, languages)
        self._engine: Any = None
        self._fallback = MockOCR(model_name=model_name, languages=languages)

    def _load_model(self) -> None:
        try:
            from paddleocr import PaddleOCR  # type: ignore

            self._engine = PaddleOCR(use_angle_cls=True, lang=self.languages[0], show_log=False)
            logger.info("paddleocr_loaded", model=self.model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("paddleocr_unavailable_using_mock", error=str(exc))
            self._engine = None
            self._fallback.load()

    def recognize(self, image: np.ndarray) -> list[dict[str, Any]]:
        if self._engine is None:
            return self._fallback.recognize(image)

        raw = self._engine.ocr(image, cls=True)
        results: list[dict[str, Any]] = []
        if not raw:
            return results
        for block in raw:
            if not block:
                continue
            for line in block:
                box, (text, conf) = line
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                results.append(
                    {
                        "text": text,
                        "confidence": float(conf),
                        "bbox": [min(xs), min(ys), max(xs), max(ys)],
                        "model": self.model_name,
                    }
                )
        logger.info("ocr_results", count=len(results), backend="paddleocr")
        return results
