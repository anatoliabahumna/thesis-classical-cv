from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = Field(default="ok", examples=["ok"])


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "code": "invalid_image",
                "message": "Uploaded file could not be decoded as an image.",
                "details": None,
            }
        }
    )

    code: str
    message: str
    details: Any | None = None


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "status": "ok",
                "pills_present": 8,
                "pills_missing": 2,
                "warnings": [],
                "timing_ms": {
                    "load_image": 4.12,
                    "preprocessing": 7.45,
                    "roi_detection": 3.2,
                    "candidate_detection": 18.9,
                    "feature_extraction": 5.8,
                    "classification": 0.12,
                    "total": 41.6,
                },
                "detection_method": "hough",
                "regions_detected": 10,
                "low_confidence_regions": 1,
                "artifacts_saved": False,
                "artifact_dir": None,
            }
        }
    )

    status: str
    pills_present: int
    pills_missing: int
    warnings: list[str]
    timing_ms: dict[str, float]
    detection_method: str | None
    regions_detected: int
    low_confidence_regions: int
    artifacts_saved: bool
    artifact_dir: str | None = None
