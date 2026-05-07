from __future__ import annotations

import copy

import cv2
import numpy as np

from blister_analysis import config as config_module
from blister_analysis.pipeline import run_pipeline


def test_pipeline_runs_on_synthetic_image(tmp_path):
    image = np.full((220, 320, 3), 232, dtype=np.uint8)
    cv2.rectangle(image, (32, 32), (288, 188), (205, 210, 198), thickness=-1)
    for center in [(92, 88), (160, 88), (228, 88), (92, 142), (160, 142), (228, 142)]:
        cv2.circle(image, center, 22, (90, 95, 86), thickness=-1)
        cv2.circle(image, center, 25, (128, 136, 122), thickness=2)

    image_path = tmp_path / "synthetic_blister.png"
    assert cv2.imwrite(str(image_path), image)

    pipeline_config = copy.deepcopy(config_module.get_default_config())
    pipeline_config["output"]["save_debug_images"] = False
    pipeline_config["output"]["save_json"] = False

    result = run_pipeline(image_path, pipeline_config, tmp_path / "output")

    assert result["input_image_name"] == "synthetic_blister.png"
    assert "pills_present" in result
    assert "pills_missing" in result
    assert "timing_ms" in result
    assert "detection" in result
