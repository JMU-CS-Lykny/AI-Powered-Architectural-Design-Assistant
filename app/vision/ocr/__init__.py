"""OCR backends."""

from app.vision.ocr.mock_ocr import MockOCR
from app.vision.ocr.paddle_ocr import PaddleOCRBackend

__all__ = ["MockOCR", "PaddleOCRBackend"]
