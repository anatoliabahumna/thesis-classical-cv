from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from .classification import classify_candidates, summarize_counts
from .detection import detect_candidates
from .features import extract_candidate_features
from ..io_utils import build_image_output_dir, image_output_name, load_image
from .preprocessing import preprocess_image
from .results import save_result_json
from .roi import crop_to_bbox, detect_blister_roi
from .visualization import save_debug_artifacts


LOGGER = logging.getLogger(__name__)


def elapsed_ms(start_time: float) -> float:
    return round((time.perf_counter() - start_time) * 1000.0, 2)


def deduplicate_messages(messages: list[str]) -> list[str]:
    seen: set[str] = set()
    deduplicated: list[str] = []
    for message in messages:
        if message and message not in seen:
            seen.add(message)
            deduplicated.append(message)
    return deduplicated


def build_status(warnings: list[str], detected_count: int) -> str:
    return "warning" if detected_count == 0 or warnings else "ok"


def run_pipeline(
    image_path: str | Path,
    config: dict[str, Any],
    output_root: str | Path,
    input_root: str | Path | None = None,
):
    image_path = Path(image_path)
    output_name = image_output_name(image_path, input_root)
    image_output_dir = build_image_output_dir(output_root, image_path, input_root)

    warnings: list[str] = []
    timings: dict[str, float] = {}
    total_start = time.perf_counter()
    output_config = config.get("output", {})
    classification_config = config.get("classification", {})

    load_start = time.perf_counter()
    original_image = load_image(image_path)
    timings["load_image"] = elapsed_ms(load_start)

    preprocess_start = time.perf_counter()
    preprocessing_result = preprocess_image(original_image, config.get("preprocessing", {}))
    grayscale = preprocessing_result["grayscale"]
    preprocessed = preprocessing_result["preprocessed"]
    timings["preprocessing"] = elapsed_ms(preprocess_start)

    roi_start = time.perf_counter()
    roi_data = detect_blister_roi(preprocessed, config.get("roi", {}))
    timings["roi_detection"] = elapsed_ms(roi_start)
    warnings.extend(roi_data.get("warnings", []))

    roi_bbox = roi_data["bbox"]
    grayscale_roi = crop_to_bbox(grayscale, roi_bbox)
    preprocessed_roi = crop_to_bbox(preprocessed, roi_bbox)

    detection_start = time.perf_counter()
    candidates, edge_map, detection_metadata = detect_candidates(
        preprocessed_roi,
        config.get("edge", {}),
        config.get("detection", {}),
    )
    timings["candidate_detection"] = elapsed_ms(detection_start)
    warnings.extend(detection_metadata.get("warnings", []))

    feature_start = time.perf_counter()
    candidates = extract_candidate_features(
        grayscale_roi,
        edge_map,
        candidates,
        classification_config,
    )
    timings["feature_extraction"] = elapsed_ms(feature_start)

    classification_start = time.perf_counter()
    candidates, classification_metadata = classify_candidates(
        candidates,
        classification_config,
    )
    timings["classification"] = elapsed_ms(classification_start)
    warnings.extend(classification_metadata.get("warnings", []))

    offset_x, offset_y = [int(value) for value in roi_data.get("offset", [0, 0])]
    for index, candidate in enumerate(candidates, start=1):
        candidate["index"] = index
        candidate["global_center_x"] = int(candidate["center_x"]) + offset_x
        candidate["global_center_y"] = int(candidate["center_y"]) + offset_y

    counts = summarize_counts(candidates)
    detected_regions = counts["detected_regions"]
    if detected_regions == 0:
        warnings.append("No pill or cavity regions were detected. Review ROI and Hough parameters first.")

    debug_artifacts: dict[str, str] = {}
    if output_config.get("save_debug_images", True):
        visualization_start = time.perf_counter()
        debug_artifacts = save_debug_artifacts(
            image_output_dir,
            original_image,
            grayscale,
            preprocessed,
            preprocessed_roi,
            edge_map,
            roi_data,
            candidates,
            counts,
        )
        timings["visualization"] = elapsed_ms(visualization_start)

    timings["total"] = elapsed_ms(total_start)
    warnings = deduplicate_messages(warnings)

    result = {
        "input_image_name": image_path.name,
        "input_image_path": str(image_path.resolve()),
        "detected_total_cavities": detected_regions,
        "detected_regions": detected_regions,
        "pills_present": counts["pills_present"],
        "pills_missing": counts["pills_missing"],
        "low_confidence_regions": counts["low_confidence_regions"],
        "status": build_status(warnings, detected_regions),
        "warnings": warnings,
        "timing_ms": timings,
        "parameters_used": config,
        "roi": {
            "bbox": {
                "x1": roi_bbox[0],
                "y1": roi_bbox[1],
                "x2": roi_bbox[2],
                "y2": roi_bbox[3],
            },
            "used_full_image": roi_data.get("used_full_image", True),
            "score": roi_data.get("score"),
        },
        "detection": detection_metadata,
        "candidates": candidates,
        "artifacts": debug_artifacts,
    }

    if output_config.get("save_json", True):
        result_json = save_result_json(
            result,
            image_output_dir,
            output_name,
            pretty=bool(output_config.get("pretty_json", True)),
        )
        result["result_json"] = str(result_json)

    LOGGER.info(
        "%s | detected=%d present=%d missing=%d low_conf=%d method=%s",
        image_path.name,
        result["detected_total_cavities"],
        result["pills_present"],
        result["pills_missing"],
        result["low_confidence_regions"],
        detection_metadata.get("selected_method"),
    )
    return result
