from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def circular_mask(shape, center_x: int, center_y: int, radius: int, inner_ratio: float = 0.0, outer_ratio: float = 1.0):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    outer_radius = max(1, int(round(radius * outer_ratio)))
    cv2.circle(mask, (center_x, center_y), outer_radius, 255, thickness=-1)

    if inner_ratio > 0:
        inner_radius = int(round(radius * inner_ratio))
        if inner_radius > 0:
            cv2.circle(mask, (center_x, center_y), inner_radius, 0, thickness=-1)

    return mask


def masked_mean(image, mask) -> float:
    selected = image[mask > 0]
    if selected.size == 0:
        return 0.0
    return float(selected.mean())


def edge_density(edge_map, mask) -> float:
    mask_pixels = np.count_nonzero(mask)
    if mask_pixels == 0:
        return 0.0
    edge_pixels = np.count_nonzero(edge_map[mask > 0])
    return float(edge_pixels) / float(mask_pixels)


def extract_candidate_features(
    grayscale_roi,
    edge_map,
    candidates: list[dict[str, Any]],
    classification_config: dict[str, Any],
):
    center_ratio = float(classification_config.get("center_ratio", 0.50))
    ring_inner_ratio = float(classification_config.get("ring_inner_ratio", 0.62))
    ring_outer_ratio = float(classification_config.get("ring_outer_ratio", 0.95))

    enriched_candidates = []

    for candidate in candidates:
        center_x = int(candidate["center_x"])
        center_y = int(candidate["center_y"])
        radius = int(candidate["radius"])

        region_mask = circular_mask(grayscale_roi.shape, center_x, center_y, radius, outer_ratio=0.95)
        center_mask = circular_mask(grayscale_roi.shape, center_x, center_y, radius, outer_ratio=center_ratio)
        ring_mask = circular_mask(
            grayscale_roi.shape,
            center_x,
            center_y,
            radius,
            inner_ratio=ring_inner_ratio,
            outer_ratio=ring_outer_ratio,
        )

        region_mean = masked_mean(grayscale_roi, region_mask)
        center_mean = masked_mean(grayscale_roi, center_mask)
        ring_mean = masked_mean(grayscale_roi, ring_mask)

        features = {
            "mean_intensity": region_mean,
            "edge_density": edge_density(edge_map, region_mask),
            "center_mean_intensity": center_mean,
            "ring_mean_intensity": ring_mean,
            "center_ring_contrast": abs(center_mean - ring_mean),
            "region_area_px": int(np.count_nonzero(region_mask)),
        }

        enriched_candidate = dict(candidate)
        enriched_candidate["features"] = features
        enriched_candidates.append(enriched_candidate)

    return enriched_candidates
