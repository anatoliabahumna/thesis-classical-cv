from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(
        description="Compare predicted blister counts against a simple CSV ground truth file.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="CSV with columns: image_name, expected_present, expected_missing",
    )

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--predictions-dir",
        type=Path,
        help="Directory containing per-image *_result.json files.",
    )
    source_group.add_argument(
        "--predictions-csv",
        type=Path,
        help="CSV produced by the batch runner, usually data/output/batch_summary.csv.",
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Optional path for a detailed evaluation report CSV.",
    )
    return parser


def read_csv_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def load_ground_truth(path: Path):
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError(f"Ground truth CSV has no data rows: {path}")

    expected_columns = {"image_name", "expected_present", "expected_missing"}
    if not expected_columns.issubset(set(rows[0].keys())):
        missing = expected_columns - set(rows[0].keys())
        raise ValueError(f"Ground truth CSV is missing columns: {sorted(missing)}")

    ground_truth = {}
    for row in rows:
        image_name = row["image_name"].strip()
        if image_name in ground_truth:
            raise ValueError(
                f"Duplicate image_name in ground truth CSV: '{image_name}'. "
                "Each image name must be unique."
            )
        ground_truth[image_name] = {
            "expected_present": int(row["expected_present"]),
            "expected_missing": int(row["expected_missing"]),
        }
    return ground_truth


def _check_duplicate_prediction(predictions: dict, image_name: str, source: str):
    if image_name in predictions:
        raise ValueError(
            f"Duplicate prediction for image_name '{image_name}' "
            f"(from {source} and {predictions[image_name]['source']}). "
            "Ensure image filenames are unique across subdirectories."
        )


def load_predictions_from_dir(predictions_dir: Path):
    predictions = {}
    for result_path in sorted(predictions_dir.rglob("*_result.json")):
        with result_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)

        image_name = result.get("input_image_name")
        if not image_name:
            continue

        _check_duplicate_prediction(predictions, image_name, str(result_path))
        predictions[image_name] = {
            "predicted_present": int(result.get("pills_present", 0)),
            "predicted_missing": int(result.get("pills_missing", 0)),
            "source": str(result_path),
        }
    return predictions


def load_predictions_from_csv(predictions_csv: Path):
    predictions = {}
    for row in read_csv_rows(predictions_csv):
        image_name = row["image_name"].strip()
        _check_duplicate_prediction(predictions, image_name, str(predictions_csv))
        predictions[image_name] = {
            "predicted_present": int(row["pills_present"]),
            "predicted_missing": int(row["pills_missing"]),
            "source": row.get("result_json", ""),
        }
    return predictions


def evaluate(ground_truth: dict, predictions: dict):
    report_rows = []
    exact_matches = 0
    total_present_abs_error = 0
    total_missing_abs_error = 0
    missing_predictions = 0

    for image_name, expected in sorted(ground_truth.items()):
        prediction = predictions.get(image_name)
        if prediction is None:
            missing_predictions += 1
            report_rows.append(
                {
                    "image_name": image_name,
                    "expected_present": expected["expected_present"],
                    "expected_missing": expected["expected_missing"],
                    "predicted_present": "",
                    "predicted_missing": "",
                    "present_abs_error": "",
                    "missing_abs_error": "",
                    "exact_match": "no",
                    "prediction_found": "no",
                    "source": "",
                }
            )
            continue

        present_abs_error = abs(prediction["predicted_present"] - expected["expected_present"])
        missing_abs_error = abs(prediction["predicted_missing"] - expected["expected_missing"])
        exact_match = present_abs_error == 0 and missing_abs_error == 0

        if exact_match:
            exact_matches += 1

        total_present_abs_error += present_abs_error
        total_missing_abs_error += missing_abs_error

        report_rows.append(
            {
                "image_name": image_name,
                "expected_present": expected["expected_present"],
                "expected_missing": expected["expected_missing"],
                "predicted_present": prediction["predicted_present"],
                "predicted_missing": prediction["predicted_missing"],
                "present_abs_error": present_abs_error,
                "missing_abs_error": missing_abs_error,
                "exact_match": "yes" if exact_match else "no",
                "prediction_found": "yes",
                "source": prediction.get("source", ""),
            }
        )

    unmatched_predictions = sorted(set(predictions.keys()) - set(ground_truth.keys()))

    matched_rows = len(report_rows) - missing_predictions
    summary = {
        "images_in_ground_truth": len(ground_truth),
        "matched_predictions": matched_rows,
        "missing_predictions": missing_predictions,
        "unmatched_predictions": len(unmatched_predictions),
        "unmatched_prediction_names": unmatched_predictions,
        "mean_present_abs_error": (total_present_abs_error / matched_rows) if matched_rows else None,
        "mean_missing_abs_error": (total_missing_abs_error / matched_rows) if matched_rows else None,
        "exact_match_rate": (exact_matches / matched_rows) if matched_rows else None,
    }
    return report_rows, summary


def write_report_csv(report_rows: list[dict], output_csv: Path):
    fieldnames = [
        "image_name",
        "expected_present",
        "expected_missing",
        "predicted_present",
        "predicted_missing",
        "present_abs_error",
        "missing_abs_error",
        "exact_match",
        "prediction_found",
        "source",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)


def main():
    parser = build_parser()
    args = parser.parse_args()

    ground_truth = load_ground_truth(args.ground_truth)
    if args.predictions_dir:
        predictions = load_predictions_from_dir(args.predictions_dir)
    else:
        predictions = load_predictions_from_csv(args.predictions_csv)

    report_rows, summary = evaluate(ground_truth, predictions)

    print(f"Ground-truth images: {summary['images_in_ground_truth']}")
    print(f"Matched predictions: {summary['matched_predictions']}")
    print(f"Missing predictions: {summary['missing_predictions']}")

    if summary["unmatched_predictions"]:
        print(f"Unmatched predictions (no ground truth): {summary['unmatched_predictions']}")
        for name in summary["unmatched_prediction_names"]:
            print(f"  {name}")

    if summary["matched_predictions"]:
        print(f"Mean absolute error (present): {summary['mean_present_abs_error']:.3f}")
        print(f"Mean absolute error (missing): {summary['mean_missing_abs_error']:.3f}")
        print(f"Exact match rate: {summary['exact_match_rate']:.3f}")
    else:
        print("No matching predictions were found.")

    if args.output_csv:
        write_report_csv(report_rows, args.output_csv)
        print(f"Evaluation report CSV: {args.output_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
