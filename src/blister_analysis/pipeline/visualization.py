from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..io_utils import ensure_dir


def save_image(path: Path, image) -> str:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image)
    return str(path)


def draw_roi_box(image, roi_data: dict[str, Any]):
    annotated = image.copy()
    box_points = roi_data.get("box_points")
    if box_points:
        contour = np.array(box_points, dtype=np.int32)
        cv2.polylines(annotated, [contour], True, (255, 0, 0), 2)
    return annotated


def draw_candidate_overlay(image, roi_data: dict[str, Any], candidates: list[dict[str, Any]]):
    overlay = draw_roi_box(image, roi_data)
    offset_x, offset_y = roi_data.get("offset", [0, 0])

    for candidate in candidates:
        color = (0, 255, 255) if candidate.get("method") == "hough" else (255, 255, 0)
        center = (
            int(candidate["center_x"]) + int(offset_x),
            int(candidate["center_y"]) + int(offset_y),
        )
        radius = int(candidate["radius"])
        cv2.circle(overlay, center, radius, color, 2)
        cv2.circle(overlay, center, 2, color, -1)

    return overlay


def draw_final_annotation(image, roi_data: dict[str, Any], candidates: list[dict[str, Any]], counts: dict[str, int]):
    annotated = draw_roi_box(image, roi_data)
    offset_x, offset_y = roi_data.get("offset", [0, 0])

    for candidate in candidates:
        classification = candidate.get("classification", {})
        label = classification.get("label", "missing")
        low_confidence = classification.get("low_confidence", False)

        if low_confidence:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0) if label == "present" else (0, 0, 255)

        center = (
            int(candidate["center_x"]) + int(offset_x),
            int(candidate["center_y"])+ int(offset_y),
        )
        radius = int(candidate["radius"])
        cv2.circle(annotated, center, radius, color, 2)
        cv2.circle(annotated, center, 2, color, -1)

        text = f"{label[0].upper()}{'?' if low_confidence else ''}"
        text_y = max(20, center[1] - radius - 6)
        cv2.putText(
            annotated,
            text,
            (max(4, center[0] - radius), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    summary_lines = [
        f"present: {counts['pills_present']}",
        f"missing: {counts['pills_missing']}",
        f"detected: {counts['detected_regions']}",
    ]

    line_height = 22
    box_height = 14 + line_height * len(summary_lines)
    cv2.rectangle(annotated, (10, 10), (240, box_height), (15, 15, 15), -1)

    for index, line in enumerate(summary_lines, start=1):
        cv2.putText(
            annotated,
            line,
            (18, 10 + index * line_height - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def save_debug_artifacts(
    output_dir: str | Path,
    original_image,
    grayscale_image,
    preprocessed_image,
    roi_preprocessed_image,
    edge_map,
    roi_data: dict[str, Any],
    candidates: list[dict[str, Any]],
    counts: dict[str, int],
):
    base_dir = ensure_dir(Path(output_dir) / "debug")

    grayscale_bgr = cv2.cvtColor(grayscale_image, cv2.COLOR_GRAY2BGR)
    preprocessed_bgr = cv2.cvtColor(preprocessed_image, cv2.COLOR_GRAY2BGR)
    roi_preprocessed_bgr = cv2.cvtColor(roi_preprocessed_image, cv2.COLOR_GRAY2BGR)
    edge_bgr = cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)

    paths = {
        "grayscale": save_image(base_dir / "01_grayscale.png", grayscale_bgr),
        "preprocessed": save_image(base_dir / "02_preprocessed.png", preprocessed_bgr),
        "roi_preprocessed": save_image(base_dir / "03_roi_preprocessed.png", roi_preprocessed_bgr),
        "edge_map": save_image(base_dir / "04_edge_map.png", edge_bgr),
        "candidates_overlay": save_image(
            base_dir / "05_candidates_overlay.png",
            draw_candidate_overlay(original_image, roi_data, candidates),
        ),
        "final_annotated": save_image(
            base_dir / "06_final_annotated.png",
            draw_final_annotation(original_image, roi_data, candidates, counts),
        ),
    }
    return paths
