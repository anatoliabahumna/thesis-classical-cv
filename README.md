# Classical Blister MVP

Author: Anatoli Abahumna

Classical computer vision pipeline for detecting pill presence and absence in blister-pack images. This is Method 1 (non-ML baseline) for my diploma thesis.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Single image:

```bash
python -m src.main --image data/input/sample.jpg
```

Folder of images:

```bash
python -m src.main --input-dir data/input
```

Add `--recursive` to include subfolders.

## Outputs

Results go to `data/output/`. Each image gets its own folder with a `_result.json` and a `debug/` folder with intermediate stage images. A `batch_summary.csv` is also written.

## Evaluation

Create a ground-truth CSV:

```csv
image_name,expected_present,expected_missing
sample1.jpg,8,2
sample2.jpg,10,0
```

Run evaluation:

```bash
python scripts/evaluate_csv.py \
  --ground-truth data/input/ground_truth.csv \
  --predictions-csv data/output/batch_summary.csv \
  --output-csv data/output/evaluation_report.csv
```

Reports mean absolute error per count and exact match rate.

Image filenames must be unique across subdirectories.

## Configuration

All parameters are in `configs/default.yaml`. The most important ones to tune are the Hough circle radii (`detection.hough.minRadius`, `maxRadius`) and the classification thresholds (`classification.present.*`, `classification.missing.*`).

See `docs/method1_pipeline.md` for a description of each pipeline stage.
