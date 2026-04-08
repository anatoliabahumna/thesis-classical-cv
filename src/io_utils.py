from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2


def load_config(config_path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyYAML is required to read the config file. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def load_image(image_path: str | Path):
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def discover_images(
    image_path: str | Path | None,
    input_dir: str | Path | None,
    recursive: bool,
    supported_extensions: list[str],
) -> list[Path]:
    if image_path and input_dir:
        raise ValueError("Provide either --image or --input-dir, not both.")

    if image_path:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        return [path]

    if not input_dir:
        raise ValueError("Provide --image or --input-dir.")

    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")

    allowed = {suffix.lower() for suffix in supported_extensions}
    iterator = root.rglob("*") if recursive else root.glob("*")
    images = [path for path in iterator if path.is_file() and path.suffix.lower() in allowed]
    return sorted(images)


def sanitize_name(value: str) -> str:
    collapsed = value.replace("\\", "/")
    safe = re.sub(r"[^A-Za-z0-9._/-]+", "_", collapsed)
    safe = safe.strip("._/")
    return safe.replace("/", "__") or "image"


def image_output_name(image_path: str | Path, input_root: str | Path | None = None) -> str:
    path = Path(image_path)
    if input_root:
        root = Path(input_root)
        try:
            relative = path.relative_to(root)
            return sanitize_name(str(relative.with_suffix("")))
        except ValueError:
            pass
    return sanitize_name(path.stem)


def build_image_output_dir(
    output_root: str | Path,
    image_path: str | Path,
    input_root: str | Path | None = None,
) -> Path:
    directory = Path(output_root) / image_output_name(image_path, input_root)
    return ensure_dir(directory)
