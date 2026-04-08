from __future__ import annotations

from typing import Any

import cv2


def odd_kernel_size(value: Any, default: int) -> int:
    kernel_size = int(value) if value is not None else default
    if kernel_size <= 1:
        return 1
    return kernel_size if kernel_size % 2 == 1 else kernel_size + 1


def preprocess_image(image, config: dict[str, Any]) -> dict[str, Any]:
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    preprocessed = grayscale.copy()

    if config.get("normalize", False):
        preprocessed = cv2.normalize(preprocessed, None, 0, 255, cv2.NORM_MINMAX)

    clahe_config = config.get("clahe", {})
    if clahe_config.get("enabled", False):
        tile_grid_size = int(clahe_config.get("tile_grid_size", 8))
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_config.get("clip_limit", 2.0)),
            tileGridSize=(tile_grid_size, tile_grid_size),
        )
        preprocessed = clahe.apply(preprocessed)

    median_blur_kernel = odd_kernel_size(config.get("median_blur_kernel", 5), 5)
    if median_blur_kernel > 1:
        preprocessed = cv2.medianBlur(preprocessed, median_blur_kernel)

    gaussian_blur_kernel = odd_kernel_size(config.get("gaussian_blur_kernel", 3), 3)
    if gaussian_blur_kernel > 1:
        preprocessed = cv2.GaussianBlur(preprocessed, (gaussian_blur_kernel, gaussian_blur_kernel), 0)

    return {
        "grayscale": grayscale,
        "preprocessed": preprocessed,
    }
