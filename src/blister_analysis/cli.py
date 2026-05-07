from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .io_utils import discover_images, ensure_dir, load_config
from .pipeline import run_pipeline
from .pipeline.results import write_batch_summary


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Controlled classical OpenCV blister-pack pill presence and absence analyzer."
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="Path to a single blister image.")
    group.add_argument("--input-dir", type=Path, help="Directory of blister images.")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output"),
        help="Directory where outputs will be written.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for images under --input-dir.",
    )
    return parser


def configure_logging(config: dict):
    log_level = config.get("logging", {}).get("level", "INFO").upper()
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO), format="%(levelname)s: %(message)s")


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    configure_logging(config)

    supported_extensions = config.get("batch", {}).get(
        "supported_extensions",
        [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],
    )

    ensure_dir(args.output_dir)

    images = discover_images(args.image, args.input_dir, args.recursive, supported_extensions)
    if not images:
        parser.error("No images found for the provided input.")

    input_root = args.input_dir if args.input_dir else None
    results = []
    failed_images = []

    for image_path in images:
        try:
            result = run_pipeline(image_path, config, args.output_dir, input_root=input_root)
            results.append(result)
            print(
                f"{result['input_image_name']}: detected={result['detected_total_cavities']} "
                f"present={result['pills_present']} missing={result['pills_missing']} "
                f"status={result['status']}"
            )
        except Exception as exc:  # pragma: no cover - CLI guard for batch runs
            logging.exception("Failed to process %s", image_path)
            failed_images.append({"image": str(image_path), "error": str(exc)})
            print(f"{image_path.name}: failed ({exc})")

    if len(results) > 1:
        batch_paths = write_batch_summary(results, args.output_dir)
        print(f"Batch summary CSV: {batch_paths['csv']}")
        print(f"Batch summary JSON: {batch_paths['json']}")

    if failed_images:
        print(f"Failed images: {len(failed_images)}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
