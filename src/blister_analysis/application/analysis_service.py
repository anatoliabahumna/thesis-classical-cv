from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

from .. import config as app_config
from ..io_utils import ensure_dir, image_output_name, sanitize_name
from ..pipeline import run_pipeline
from .errors import InvalidImageError, UnsupportedImageTypeError
from .models import AnalysisSummary


SUPPORTED_MIME_TYPES = {
    "application/octet-stream",
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/tiff",
    "image/x-ms-bmp",
}


def validate_upload_metadata(filename: str | None, content_type: str | None) -> str:
    if not filename:
        raise UnsupportedImageTypeError("Uploaded file must include a filename.")

    safe_name = Path(filename).name
    suffix = Path(safe_name).suffix.lower()
    normalized_content_type = (content_type or "").split(";")[0].strip().lower()
    supported_extensions = app_config.get_supported_extensions()

    if suffix not in supported_extensions:
        raise UnsupportedImageTypeError(
            "Unsupported image extension.",
            details={
                "filename": safe_name,
                "supported_extensions": sorted(supported_extensions),
            },
        )

    if normalized_content_type and normalized_content_type not in SUPPORTED_MIME_TYPES:
        raise UnsupportedImageTypeError(
            "Unsupported image MIME type.",
            details={
                "content_type": normalized_content_type,
                "supported_mime_types": sorted(SUPPORTED_MIME_TYPES),
            },
        )

    sanitized_stem = sanitize_name(Path(safe_name).stem)
    return f"{sanitized_stem}{suffix}"


def build_request_config(save_artifacts: bool) -> dict[str, Any]:
    config = app_config.get_default_config()
    output_config = config.setdefault("output", {})
    output_config["save_debug_images"] = save_artifacts
    output_config["save_json"] = save_artifacts
    return config


def summarize_pipeline_result(result: dict[str, Any], save_artifacts: bool, artifact_dir: Path | None) -> AnalysisSummary:
    detection = result.get("detection", {})
    regions_detected = result.get("detected_regions", result.get("detected_total_cavities", 0))

    return AnalysisSummary(
        status=str(result.get("status", "ok")),
        pills_present=int(result.get("pills_present", 0)),
        pills_missing=int(result.get("pills_missing", 0)),
        warnings=[str(message) for message in result.get("warnings", [])],
        timing_ms={str(key): float(value) for key, value in result.get("timing_ms", {}).items()},
        detection_method=detection.get("selected_method"),
        regions_detected=int(regions_detected),
        low_confidence_regions=int(result.get("low_confidence_regions", 0)),
        artifacts_saved=save_artifacts,
        artifact_dir=str(artifact_dir.resolve()) if artifact_dir else None,
    )


def analyze_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
    save_artifacts: bool,
) -> AnalysisSummary:
    safe_filename = validate_upload_metadata(filename, content_type)
    if not data:
        raise InvalidImageError("Uploaded file is empty.")

    if save_artifacts:
        request_root = ensure_dir(app_config.API_OUTPUT_ROOT / uuid.uuid4().hex)
        return analyze_in_request_dir(request_root, safe_filename, data, save_artifacts=True)

    with tempfile.TemporaryDirectory(prefix="blister-api-") as temporary_dir:
        request_root = Path(temporary_dir)
        return analyze_in_request_dir(request_root, safe_filename, data, save_artifacts=False)


def analyze_in_request_dir(
    request_root: Path,
    filename: str,
    data: bytes,
    *,
    save_artifacts: bool,
) -> AnalysisSummary:
    input_dir = ensure_dir(request_root / "input")
    output_root = ensure_dir(request_root / "output")
    image_path = input_dir / filename
    image_path.write_bytes(data)

    config = build_request_config(save_artifacts)

    try:
        result = run_pipeline(image_path, config, output_root)
    except FileNotFoundError as exc:
        raise InvalidImageError("Uploaded file could not be decoded as an image.") from exc

    artifact_dir = output_root / image_output_name(image_path) if save_artifacts else None
    return summarize_pipeline_result(result, save_artifacts, artifact_dir)
