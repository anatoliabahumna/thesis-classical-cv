from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..application.errors import InvalidImageError, UnsupportedImageTypeError
from .errors import ApiError
from .routes import api_router, legacy_router, page_router
from .schemas import ErrorResponse


LOGGER = logging.getLogger(__name__)


def validation_details(exc: RequestValidationError) -> list[dict[str, object]]:
    details: list[dict[str, object]] = []
    for error in exc.errors():
        details.append(
            {
                "loc": list(error.get("loc", [])),
                "message": str(error.get("msg", "")),
                "type": str(error.get("type", "")),
            }
        )
    return details


def create_app() -> FastAPI:
    application = FastAPI(
        title="Controlled Blister Analysis Service",
        version="0.1.0",
        description=(
            "Classical OpenCV service component for top-down blister-pack "
            "pill presence and absence analysis under controlled capture conditions."
        ),
    )
    application.include_router(page_router)
    application.include_router(api_router)
    application.include_router(legacy_router)

    @application.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(code=exc.code, message=exc.message, details=exc.details).model_dump(mode="json"),
        )

    @application.exception_handler(UnsupportedImageTypeError)
    async def unsupported_image_type_handler(request: Request, exc: UnsupportedImageTypeError) -> JSONResponse:
        return JSONResponse(
            status_code=415,
            content=ErrorResponse(
                code="unsupported_image_type",
                message=exc.message,
                details=exc.details,
            ).model_dump(mode="json"),
        )

    @application.exception_handler(InvalidImageError)
    async def invalid_image_handler(request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                code="invalid_image",
                message=exc.message,
                details=exc.details,
            ).model_dump(mode="json"),
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code="validation_error",
                message="Request validation failed.",
                details=validation_details(exc),
            ).model_dump(mode="json"),
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("Unexpected API failure while handling %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                code="internal_error",
                message="Unexpected internal failure.",
                details=None,
            ).model_dump(mode="json"),
        )

    return application


app = create_app()
