from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def odd_block_size(value: Any, default: int) -> int:
    block_size = int(value) if value is not None else default
    if block_size <= 1:
        return 3
    return block_size if block_size % 2 == 1 else block_size + 1


def compute_edge_map(image_gray, edge_config: dict[str, Any]):
    return cv2.Canny(
        image_gray,
        int(edge_config.get("canny_low", 50)),
        int(edge_config.get("canny_high", 150)),
    )


def remove_border_candidates(candidates: list[dict[str, Any]], width: int, height: int, border_margin: int):
    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        x = int(candidate["center_x"])
        y = int(candidate["center_y"])
        radius = int(candidate["radius"])
        if x - radius < border_margin:
            continue
        if y - radius < border_margin:
            continue
        if x + radius >= width - border_margin:
            continue
        if y + radius >= height - border_margin:
            continue
        filtered.append(candidate)
    return filtered


def deduplicate_candidates(candidates: list[dict[str, Any]], overlap_distance_ratio: float):
    deduplicated: list[dict[str, Any]] = []

    for candidate in sorted(candidates, key=lambda item: item["radius"], reverse=True):
        keep = True
        for existing in deduplicated:
            dx = float(candidate["center_x"] - existing["center_x"])
            dy = float(candidate["center_y"] - existing["center_y"])
            distance = math.hypot(dx, dy)
            min_radius = min(float(candidate["radius"]), float(existing["radius"]))
            if distance < overlap_distance_ratio * min_radius:
                keep = False
                break
        if keep:
            deduplicated.append(candidate)

    return sorted(deduplicated, key=lambda item: (item["center_y"], item["center_x"]))


def detect_hough_circles(image_gray, hough_config: dict[str, Any]):
    circles = cv2.HoughCircles(
        image_gray,
        cv2.HOUGH_GRADIENT,
        dp=float(hough_config.get("dp", 1.2)),
        minDist=float(hough_config.get("minDist", 24)),
        param1=float(hough_config.get("param1", 120)),
        param2=float(hough_config.get("param2", 20)),
        minRadius=int(hough_config.get("minRadius", 10)),
        maxRadius=int(hough_config.get("maxRadius", 30)),
    )

    if circles is None:
        return []

    candidates = []
    for center_x, center_y, radius in np.round(circles[0]).astype(int):
        candidates.append(
            {
                "center_x": int(center_x),
                "center_y": int(center_y),
                "radius": int(radius),
                "method": "hough",
            }
        )
    return candidates


def detect_contour_candidates(image_gray, edge_map, fallback_config: dict[str, Any]):
    block_size = odd_block_size(fallback_config.get("threshold_block_size", 31), 31)
    threshold_c = int(fallback_config.get("threshold_c", 4))
    adaptive = cv2.adaptiveThreshold(
        image_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        threshold_c,
    )

    kernel_size = max(3, int(fallback_config.get("morph_kernel", 5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    combined = cv2.bitwise_or(adaptive, edge_map)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_contour_area = float(fallback_config.get("min_contour_area", 120))
    max_contour_area = float(fallback_config.get("max_contour_area", 5000))
    min_circularity = float(fallback_config.get("min_circularity", 0.55))
    min_aspect_ratio = float(fallback_config.get("min_aspect_ratio", 0.55))
    max_aspect_ratio = float(fallback_config.get("max_aspect_ratio", 1.45))

    candidates: list[dict[str, Any]] = []

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < min_contour_area or contour_area > max_contour_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        circularity = (4.0 * math.pi * contour_area) / (perimeter * perimeter)

        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (center_x, center_y), (axis_a, axis_b), _ = ellipse
            major_axis = max(axis_a, axis_b)
            minor_axis = min(axis_a, axis_b)
            aspect_ratio = minor_axis / major_axis if major_axis > 0 else 0.0
            radius = int(round((major_axis + minor_axis) / 4.0))
        else:
            (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
            aspect_ratio = 1.0

        if radius <= 0:
            continue
        if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
            continue
        if circularity < min_circularity and aspect_ratio < 0.9:
            continue

        candidates.append(
            {
                "center_x": int(round(center_x)),
                "center_y": int(round(center_y)),
                "radius": int(round(radius)),
                "method": "contour_fallback",
                "circularity": float(circularity),
                "aspect_ratio": float(aspect_ratio),
            }
        )

    return candidates


def validate_candidates(candidates: list[dict[str, Any]], validation_config: dict[str, Any]):
    warnings: list[str] = []
    candidate_count = len(candidates)

    min_regions = int(validation_config.get("min_regions", 1))
    max_regions = int(validation_config.get("max_regions", 9999))
    if candidate_count < min_regions:
        warnings.append(
            f"Detected only {candidate_count} candidate regions, below the configured minimum of {min_regions}."
        )
    if candidate_count > max_regions:
        warnings.append(
            f"Detected {candidate_count} candidate regions, above the configured maximum of {max_regions}."
        )

    if candidate_count >= 2:
        radii = np.array([candidate["radius"] for candidate in candidates], dtype=np.float32)
        mean_radius = float(radii.mean())
        std_radius = float(radii.std())
        if mean_radius > 0:
            radius_std_ratio = std_radius / mean_radius
            if radius_std_ratio > float(validation_config.get("max_radius_std_ratio", 0.45)):
                warnings.append(
                    "Candidate radii vary more than expected. Hough parameters may need retuning."
                )

    return len(warnings) == 0, warnings


def detect_candidates(image_gray, edge_config: dict[str, Any], detection_config: dict[str, Any]):
    edge_map = compute_edge_map(image_gray, edge_config)
    height, width = image_gray.shape[:2]
    border_margin = int(detection_config.get("border_margin", 4))
    overlap_distance_ratio = float(detection_config.get("overlap_distance_ratio", 0.60))
    hough_config = detection_config.get("hough", {})
    validation_config = detection_config.get("validation", {})
    fallback_config = detection_config.get("fallback", {})

    hough_candidates: list[dict[str, Any]] = []
    if hough_config.get("enabled", True):
        hough_candidates = detect_hough_circles(image_gray, hough_config)
        hough_candidates = remove_border_candidates(hough_candidates, width, height, border_margin)
        hough_candidates = deduplicate_candidates(hough_candidates, overlap_distance_ratio)

    hough_valid, hough_warnings = validate_candidates(
        hough_candidates,
        validation_config,
    )

    selected_candidates = hough_candidates
    selected_method = "hough"
    warnings: list[str] = []
    fallback_candidates: list[dict[str, Any]] = []

    if not hough_valid and fallback_config.get("enabled", True):
        fallback_candidates = detect_contour_candidates(
            image_gray,
            edge_map,
            fallback_config,
        )
        fallback_candidates = remove_border_candidates(fallback_candidates, width, height, border_margin)
        fallback_candidates = deduplicate_candidates(fallback_candidates, overlap_distance_ratio)

        if fallback_candidates:
            selected_candidates = fallback_candidates
            selected_method = "contour_fallback"
            warnings.append("Switched to contour fallback because Hough detections did not pass validation.")
            warnings.extend(hough_warnings)

            fallback_valid, fallback_warnings = validate_candidates(
                fallback_candidates,
                validation_config,
            )
            if not fallback_valid:
                warnings.extend(fallback_warnings)
                warnings.append(
                    "Contour fallback candidates also look noisy; inspect the debug overlays and tune the config."
                )
        else:
            selected_candidates = hough_candidates
            warnings.extend(hough_warnings)
            warnings.append("Contour fallback returned no candidates; retaining the Hough result.")
    elif not hough_valid:
        warnings.extend(hough_warnings)

    metadata = {
        "selected_method": selected_method,
        "hough_candidate_count": len(hough_candidates),
        "fallback_candidate_count": len(fallback_candidates),
        "warnings": warnings,
    }
    return selected_candidates, edge_map, metadata
