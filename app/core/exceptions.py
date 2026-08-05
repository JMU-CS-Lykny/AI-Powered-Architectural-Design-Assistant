"""Domain-specific exceptions."""

from __future__ import annotations


class ArchAssistantError(Exception):
    """Base application error."""

    def __init__(self, message: str, code: str = "app_error") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


class NotFoundError(ArchAssistantError):
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(message, code="not_found")


class ValidationError(ArchAssistantError):
    def __init__(self, message: str = "Validation failed") -> None:
        super().__init__(message, code="validation_error")


class PipelineError(ArchAssistantError):
    def __init__(self, message: str = "Pipeline failed") -> None:
        super().__init__(message, code="pipeline_error")


class ModelNotAvailableError(ArchAssistantError):
    def __init__(self, message: str = "Model backend unavailable") -> None:
        super().__init__(message, code="model_unavailable")
