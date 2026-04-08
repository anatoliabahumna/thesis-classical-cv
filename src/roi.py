from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def crop_to_bbox(image, bbox: list[int]):
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2].copy()


def full_image_roi(image_shape) -> dict[str, Any]:
    height, width = image_shape[:2]
    return {
        "bbox": [0, 0, width, height],
        "offset": [0, 0],
        "used_full_image": True,
        "box_points": None,
        "score": None,
        "warnings": [],
    }


def detect_blister_roi(image_gray, config: dict[str, Any]) -> dict[str, Any]:
    height, width = image_gray.shape[:2]

    if not config.get("enabled", True):
        return full_image_roi(image_gray.shape)

    canny_low = int(config.get("canny_low", 30))
    canny_high = int(config.get("canny_high", 120))
    edges = cv2.Canny(image_gray, canny_low, canny_high)

    kernel_size = max(3, int(config.get("morph_kernel", 9)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    merged = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    merged = cv2.dilate(merged, kernel, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(height * width)
    min_area_ratio = float(config.get("min_area_ratio", 0.10))
    min_rectangularity = float(config.get("min_rectangularity", 0.45))

    best_candidate: dict[str, Any] | None = None

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area <= 0:
            continue
        if contour_area / image_area < min_area_ratio:
            continue

        rect = cv2.minAreaRect(contour)
        rect_width, rect_height = rect[1]
        rect_area = rect_width * rect_height
        if rect_area <= 0:
            continue

        rectangularity = contour_area / rect_area
        if rectangularity < min_rectangularity:
            continue

        score = contour_area * rectangularity
        if best_candidate is None or score > best_candidate["score"]:
            best_candidate = {
                "rect": rect,
                "score": float(score),
            }

    if best_candidate is None:
        roi = full_image_roi(image_gray.shape)
        roi["warnings"].append("ROI detection was not reliable; using the full image.")
        return roi

    padding = int(config.get("padding", 20))
    box_points = cv2.boxPoints(best_candidate["rect"]).astype(int)
    x, y, box_width, box_height = cv2.boundingRect(box_points)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + box_width + padding)
    y2 = min(height, y + box_height + padding)

    return {
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
        "offset": [int(x1), int(y1)],
        "used_full_image": False,
        "box_points": box_points.tolist(),
        "score": best_candidate["score"],
        "warnings": [],
    }
