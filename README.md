# Controlled Classical CV Blister-Pack Analysis System

This project is a focused classical computer vision system for blister-pack pill presence and absence analysis. It is designed as the image-analysis service component of a smart medicine box and processes one top-down blister-pack image captured under consistent conditions.

The system is specialized for circular pills or circular blister cavities photographed with uniform lighting, stable camera distance, stable camera angle, and a tuned configuration. It uses a classical OpenCV pipeline only: no machine-learning model training, no AI inference, and no neural network dependency.

## Purpose

The system accepts one supported blister-pack image and returns structured analysis data:

- detected circular regions
- pills present
- pills missing
- low-confidence region count
- warnings
- timing by stage
- selected detection method
- optional saved JSON and debug-image artifacts

The same analysis pipeline is exposed through three interfaces:

- command-line interface for local and batch analysis
- FastAPI HTTP API for integration with a smart-medicine-box client
- plain browser interface for interactive local use

## Operating Envelope

Supported input conditions:

- one blister-pack image per analysis request
- top-down view of the blister pack
- uniform lighting
- stable camera distance and angle
- circular pills or circular blister cavities
- image scale compatible with the configured Hough radius and distance thresholds
- capture conditions matching the tuned configuration

Outside the defined operating envelope:

- uncontrolled lighting
- strong perspective distortion
- arbitrary pill shapes such as elongated capsules
- strongly varying camera distance or image scale
- general medical-image analysis
- ML or AI-based recognition workflows

## Architecture

The dependency direction is:

```text
Browser frontend -> HTTP API -> application service -> CV pipeline
CLI              -> CV pipeline
```

The pipeline is the central analysis component:

- the pipeline does not import FastAPI
- the pipeline does not know about browser uploads
- the frontend talks only to the HTTP API
- the API does not reimplement image-processing logic
- the application service adapts uploads and files into pipeline calls

## Project Layout

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── default.yaml
├── docs/
│   ├── pipeline.md
│   └── web_service.md
├── scripts/
│   └── evaluate_csv.py
├── tests/
│   ├── api/
│   │   └── test_analyze_blister.py
│   └── pipeline/
│       └── test_pipeline_smoke.py
└── src/
    └── blister_analysis/
        ├── __init__.py
        ├── cli.py
        ├── config.py
        ├── io_utils.py
        ├── application/
        │   ├── __init__.py
        │   ├── analysis_service.py
        │   ├── errors.py
        │   └── models.py
        ├── api/
        │   ├── __init__.py
        │   ├── app.py
        │   ├── errors.py
        │   ├── routes.py
        │   └── schemas.py
        ├── pipeline/
        │   ├── __init__.py
        │   ├── runner.py
        │   ├── preprocessing.py
        │   ├── roi.py
        │   ├── detection.py
        │   ├── features.py
        │   ├── classification.py
        │   ├── visualization.py
        │   └── results.py
        └── web/
            ├── __init__.py
            └── static/
                └── index.html
```

## Layer Responsibilities

### `pipeline/`

This is the classical computer vision implementation. The main entrypoint is:

```python
from blister_analysis.pipeline import run_pipeline
```

The pipeline accepts image file paths, a configuration dictionary, and an output root. It returns an internal result dictionary containing counts, timings, warnings, ROI metadata, detection metadata, candidate features, classification details, and artifact paths.

Pipeline stages:

1. image loading
2. preprocessing
3. ROI detection
4. circular candidate detection
5. feature extraction
6. rule-based classification
7. result construction
8. optional JSON and debug-image artifact generation

### `application/`

`application/analysis_service.py` adapts external requests to pipeline calls. It handles:

- upload filename validation
- extension and MIME checks
- request directory creation
- temporary storage for non-artifact API requests
- default configuration loading
- artifact saving policy
- pipeline execution
- mapping the rich pipeline result into `AnalysisSummary`

### `api/`

This is the FastAPI HTTP layer. It handles:

- app creation
- route registration
- request handling
- HTTP error mapping
- Pydantic response schemas
- OpenAPI documentation metadata

The canonical API endpoints are versioned under `/api/v1`.

### `web/`

The browser interface lives at:

```text
src/blister_analysis/web/static/index.html
```

It is plain HTML, CSS, and JavaScript. It uploads one image with `fetch()`, sends the `save_artifacts` form value, renders summary fields, displays warnings, and shows the full JSON response.

### `cli.py`

The CLI supports single-image and directory-based analysis. It is used for local runs, batch analysis, threshold tuning, output generation, and evaluation workflows.

## Technology Stack

- Python 3.10+
- FastAPI for the local HTTP API
- Pydantic v2 for typed API response schemas
- Uvicorn for local service execution
- python-multipart for file uploads
- OpenCV for image processing
- NumPy for numerical image data
- PyYAML for configuration
- pytest for tests

## Setup

From the `code/` project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

On Apple Silicon, verify the Python architecture if OpenCV installation is problematic:

```bash
python3 -c "import platform; print(platform.machine())"
```

`arm64` is preferred on Apple Silicon.

## Running The Web Service

Start the local server:

```bash
uvicorn blister_analysis.api.app:app --reload
```

Open:

- `http://127.0.0.1:8000/` for the browser interface
- `http://127.0.0.1:8000/docs` for interactive Swagger UI docs
- `http://127.0.0.1:8000/redoc` for ReDoc
- `http://127.0.0.1:8000/openapi.json` for the OpenAPI schema

## API Endpoints

### `GET /`

Serves the browser interface.

### `GET /api/v1/health`

Returns:

```json
{ "status": "ok" }
```

`GET /health` is also available as a compatibility alias.

### `POST /api/v1/analyze-blister`

Accepts `multipart/form-data`.

Fields:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `file` | image upload | yes | One supported blister-pack image |
| `save_artifacts` | boolean | no | Defaults to `false`; when `true`, saves JSON/debug artifacts |

Supported extensions are read from:

```text
configs/default.yaml -> batch.supported_extensions
```

Default supported extensions:

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`
- `.tif`
- `.tiff`

Supported MIME types:

- `image/jpeg`
- `image/png`
- `image/bmp`
- `image/tiff`
- `image/x-ms-bmp`
- `application/octet-stream` when the extension is supported

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze-blister \
  -F "file=@data/input/sample.jpg" \
  -F "save_artifacts=false"
```

Example response:

```json
{
  "status": "ok",
  "pills_present": 8,
  "pills_missing": 2,
  "warnings": [],
  "timing_ms": {
    "load_image": 4.12,
    "preprocessing": 7.45,
    "roi_detection": 3.2,
    "candidate_detection": 18.9,
    "feature_extraction": 5.8,
    "classification": 0.12,
    "total": 41.6
  },
  "detection_method": "hough",
  "regions_detected": 10,
  "low_confidence_regions": 1,
  "artifacts_saved": false,
  "artifact_dir": null
}
```

`POST /analyze-blister` is also available as a compatibility alias. New clients should use `/api/v1/analyze-blister`.

## API Error Model

All explicit API errors use this shape:

```json
{
  "code": "invalid_image",
  "message": "Uploaded file could not be decoded as an image.",
  "details": null
}
```

Expected errors:

| Status | Case |
| --- | --- |
| `400` | Supported extension/MIME, but the image cannot be decoded |
| `415` | Unsupported extension or MIME type |
| `422` | Missing or invalid multipart request field |
| `500` | Unexpected internal failure |

## Browser Frontend

The frontend is served at `GET /` and posts image data to:

```text
POST /api/v1/analyze-blister
```

The page provides:

- file picker
- `save_artifacts` checkbox
- submit button
- loading state
- result summary
- warning display
- full JSON response display

## Running The CLI

Run one image:

```bash
blister-analysis --image path/to/image.jpg
```

Run a folder:

```bash
blister-analysis --input-dir path/to/images
```

Run a folder recursively:

```bash
blister-analysis --input-dir path/to/images --recursive
```

Run with explicit config and output directory:

```bash
blister-analysis \
  --image data/input/sample.jpg \
  --config configs/default.yaml \
  --output-dir data/output
```

The module entrypoint is also available:

```bash
python -m blister_analysis.cli --image data/input/sample.jpg --config configs/default.yaml
```

## Input Locations

Recommended local input folder:

```text
data/input/
```

The API receives uploaded files from the browser or HTTP client. It does not read arbitrary server-side image paths.

## Output Locations

### CLI Output

Default CLI output root:

```text
data/output/
```

For one image named `sample.jpg`, the pipeline writes:

```text
data/output/sample/
├── debug/
│   ├── 01_grayscale.png
│   ├── 02_preprocessed.png
│   ├── 03_roi_preprocessed.png
│   ├── 04_edge_map.png
│   ├── 05_candidates_overlay.png
│   └── 06_final_annotated.png
└── sample_result.json
```

For batch CLI runs, the output root also receives:

```text
data/output/batch_summary.csv
data/output/batch_summary.json
```

### API Output With `save_artifacts=false`

When `save_artifacts=false`, the API uses a temporary request directory. It returns the JSON response to the client and does not keep debug images or result JSON after the request completes.

Response fields:

```json
{
  "artifacts_saved": false,
  "artifact_dir": null
}
```

### API Output With `save_artifacts=true`

When `save_artifacts=true`, the API stores request artifacts under:

```text
data/output/api/<request-id>/
```

The uploaded image is kept under:

```text
data/output/api/<request-id>/input/
```

The pipeline output is kept under:

```text
data/output/api/<request-id>/output/<image-name>/
```

The API response includes:

```json
{
  "artifacts_saved": true,
  "artifact_dir": "data/output/api/<request-id>/output/<image-name>"
}
```

## Configuration

Active default config:

```text
configs/default.yaml
```

The config controls:

- logging level
- output behavior
- preprocessing parameters
- ROI detection parameters
- edge detection thresholds
- Hough circle detection settings
- contour fallback detection settings
- classification thresholds
- supported batch/API image extensions

The API uses the default project configuration and does not expose arbitrary config file paths.

## Pipeline Method

At a high level, `pipeline/runner.py` performs:

1. `load_image(...)`
2. `preprocess_image(...)`
3. `detect_blister_roi(...)`
4. `detect_candidates(...)`
5. `extract_candidate_features(...)`
6. `classify_candidates(...)`
7. `summarize_counts(...)`
8. optional `save_debug_artifacts(...)`
9. optional `save_result_json(...)`

The feature set contains:

- `mean_intensity`
- `edge_density`
- `center_ring_contrast`

The rule-based classifier scores every candidate against configured present and missing thresholds. Ties are resolved through configured feature midpoints where available. A candidate is marked low confidence when the present and missing rule scores are close according to `classification.low_confidence_vote_gap`.

## Data Flow

Request flow for the browser:

```text
index.html
  -> POST /api/v1/analyze-blister
  -> api/routes.py
  -> application/analysis_service.py
  -> pipeline/runner.py
  -> pipeline modules
  -> application/AnalysisSummary
  -> api/schemas.py AnalysisResponse
  -> browser result display
```

Request flow for the CLI:

```text
blister-analysis
  -> cli.py
  -> pipeline/runner.py
  -> pipeline modules
  -> data/output/
```

## Testing

Run all tests:

```bash
pytest
```

Run API tests only:

```bash
pytest tests/api
```

Run pipeline tests only:

```bash
pytest tests/pipeline
```

Current test coverage includes:

- health endpoint
- documentation endpoints
- OpenAPI endpoint
- browser page endpoint
- missing upload validation
- unsupported type validation
- corrupt image validation
- valid image API response shape
- artifact reporting on/off
- pipeline smoke test on a synthetic image

## Evaluation Helper

Create a ground-truth CSV:

```csv
image_name,expected_present,expected_missing
sample1.jpg,8,2
sample2.jpg,10,0
```

Evaluate a batch summary:

```bash
python scripts/evaluate_csv.py \
  --ground-truth data/input/ground_truth.csv \
  --predictions-csv data/output/batch_summary.csv \
  --output-csv data/output/evaluation_report.csv
```

Evaluate per-image JSON result files:

```bash
python scripts/evaluate_csv.py \
  --ground-truth data/input/ground_truth.csv \
  --predictions-dir data/output \
  --output-csv data/output/evaluation_report.csv
```

The evaluator reports:

- matched predictions
- missing predictions
- mean absolute error for present count
- mean absolute error for missing count
- exact-match rate

## Maintenance Guide

### Tune thresholds

Edit:

```text
configs/default.yaml
```

Then run CLI analysis:

```bash
blister-analysis --image data/input/sample.jpg --config configs/default.yaml
```

Inspect:

```text
data/output/<image-name>/debug/
data/output/<image-name>/<image-name>_result.json
```

### Modify the pipeline

Edit files under:

```text
src/blister_analysis/pipeline/
```

Typical files:

- `detection.py`
- `classification.py`
- `features.py`
- `roi.py`
- `preprocessing.py`

Then run:

```bash
pytest tests/pipeline
pytest tests/api
```

### Modify the API

Edit:

```text
src/blister_analysis/api/
```

If the public response changes, update:

- `api/schemas.py`
- `tests/api/test_analyze_blister.py`
- `docs/web_service.md`
- this README

Prefer additive response changes. Avoid renaming or removing existing fields unless a new API version is created.

### Modify the frontend

Edit:

```text
src/blister_analysis/web/static/index.html
```

The frontend should only call HTTP endpoints. It should not import Python modules or rely on pipeline internals.

### Modify the web-service adapter

Edit:

```text
src/blister_analysis/application/analysis_service.py
```

This is the place for upload handling, temporary folders, artifact saving policy, and mapping pipeline output to the stable application summary.
