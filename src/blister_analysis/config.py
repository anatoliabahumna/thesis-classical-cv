from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

from .io_utils import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
API_OUTPUT_ROOT = PROJECT_ROOT / "data" / "output" / "api"


@lru_cache(maxsize=1)
def _load_default_config() -> dict[str, Any]:
    return load_config(DEFAULT_CONFIG_PATH)


def get_default_config() -> dict[str, Any]:
    return copy.deepcopy(_load_default_config())


def get_supported_extensions() -> set[str]:
    configured = get_default_config().get("batch", {}).get(
        "supported_extensions",
        [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],
    )
    return {str(extension).lower() for extension in configured}
