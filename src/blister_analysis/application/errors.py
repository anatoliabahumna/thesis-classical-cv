from __future__ import annotations

from typing import Any


class AnalysisServiceError(Exception):
    """Base class for expected analysis service failures."""

    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class UnsupportedImageTypeError(AnalysisServiceError):
    """Raised when an upload is not an allowed image type."""


class InvalidImageError(AnalysisServiceError):
    """Raised when an upload cannot be decoded as an image."""
