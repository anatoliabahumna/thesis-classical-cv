from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..io_utils import ensure_dir


def to_serializable(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    return value


def save_result_json(result: dict[str, Any], output_dir: str | Path, output_name: str, pretty: bool = True):
    directory = ensure_dir(output_dir)
    result_path = Path(directory) / f"{output_name}_result.json"

    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(
            to_serializable(result),
            handle,
            indent=2 if pretty else None,
            sort_keys=True,
        )

    return result_path


def write_batch_summary(results: list[dict[str, Any]], output_dir: str | Path):
    directory = ensure_dir(output_dir)
    csv_path = Path(directory) / "batch_summary.csv"
    json_path = Path(directory) / "batch_summary.json"

    fieldnames = [
        "image_name",
        "detected_regions",
        "pills_present",
        "pills_missing",
        "low_confidence_regions",
        "selected_method",
        "status",
        "result_json",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "image_name": result.get("input_image_name"),
                    "detected_regions": result.get("detected_regions", result.get("detected_total_cavities")),
                    "pills_present": result.get("pills_present"),
                    "pills_missing": result.get("pills_missing"),
                    "low_confidence_regions": result.get("low_confidence_regions"),
                    "selected_method": result.get("detection", {}).get("selected_method"),
                    "status": result.get("status"),
                    "result_json": result.get("result_json"),
                }
            )

    aggregate = {
        "image_count": len(results),
        "total_detected_regions": int(
            sum(result.get("detected_regions", result.get("detected_total_cavities", 0)) for result in results)
        ),
        "total_pills_present": int(sum(result.get("pills_present", 0) for result in results)),
        "total_pills_missing": int(sum(result.get("pills_missing", 0) for result in results)),
        "total_low_confidence_regions": int(sum(result.get("low_confidence_regions", 0) for result in results)),
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(aggregate), handle, indent=2, sort_keys=True)

    return {
        "csv": str(csv_path),
        "json": str(json_path),
    }
