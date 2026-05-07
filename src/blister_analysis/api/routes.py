from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse

from ..application import analyze_upload
from .schemas import AnalysisResponse, ErrorResponse, HealthResponse


STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"

page_router = APIRouter()
api_router = APIRouter(prefix="/api/v1")
legacy_router = APIRouter(include_in_schema=False)

ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Unreadable or corrupt image."},
    415: {"model": ErrorResponse, "description": "Unsupported upload type."},
    422: {"model": ErrorResponse, "description": "Request validation error."},
    500: {"model": ErrorResponse, "description": "Unexpected internal failure."},
}


@page_router.get("/", response_class=FileResponse, summary="Browser interface")
def browser_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@api_router.get("/health", response_model=HealthResponse, summary="Service health")
@legacy_router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@api_router.post(
    "/analyze-blister",
    response_model=AnalysisResponse,
    responses=ERROR_RESPONSES,
    summary="Analyze one blister-pack image",
)
@legacy_router.post(
    "/analyze-blister",
    response_model=AnalysisResponse,
    responses=ERROR_RESPONSES,
)
async def analyze_blister(
    file: Annotated[UploadFile, File(description="Single blister-pack image upload.")],
    save_artifacts: Annotated[
        bool,
        Form(description="Persist pipeline JSON and debug images under data/output/api."),
    ] = False,
) -> AnalysisResponse:
    data = await file.read()
    summary = analyze_upload(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
        save_artifacts=save_artifacts,
    )
    return AnalysisResponse.model_validate(summary, from_attributes=True)
