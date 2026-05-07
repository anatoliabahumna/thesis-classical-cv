from __future__ import annotations

from typing import Any


class ApiError(Exception):
    """Base exception for expected API failures."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class UnsupportedImageTypeError(ApiError):
    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(
            status_code=415,
            code="unsupported_image_type",
            message=message,
            details=details,
        )


class InvalidImageError(ApiError):
    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(
            status_code=400,
            code="invalid_image",
            message=message,
            details=details,
        )
