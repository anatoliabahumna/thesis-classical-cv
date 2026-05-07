# Smart Medicine Box Analysis Service

This document describes the HTTP service layer for the controlled classical CV blister-pack analysis system. The service exposes the OpenCV pipeline through a local FastAPI interface for a smart medicine box workflow.

The analysis component is specialized for one top-down blister-pack image captured with uniform lighting, stable camera distance, stable camera angle, and circular pills or circular blister cavities.

## Architectural Position

The service is one interface around the classical CV pipeline:

```text
browser/client -> FastAPI routes -> application analysis service -> CV pipeline
CLI            -> CV pipeline
```

Important paths:

```text
src/blister_analysis/pipeline/
src/blister_analysis/api/
src/blister_analysis/application/analysis_service.py
src/blister_analysis/web/static/index.html
```

The HTTP layer handles uploads, validation, response schemas, and error mapping. The pipeline handles image processing and classification.

## Stack

- FastAPI for the HTTP interface
- Uvicorn for local service execution
- Pydantic v2 for response schemas
- OpenCV, NumPy, and PyYAML for the analysis stack
- python-multipart for uploaded image files

The analysis method is classical CV only. It does not train machine-learning models, does not run AI inference, and does not depend on neural networks.

## Run Locally

From the `code/` project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

Start the service:

```bash
uvicorn blister_analysis.api.app:app --reload
```

Open:

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/redoc`
- `http://127.0.0.1:8000/openapi.json`

The CLI uses the same pipeline:

```bash
blister-analysis --image data/input/sample.jpg --config configs/default.yaml
```

## Endpoints

### `GET /`

Serves the browser interface.

### `GET /api/v1/health`

Returns:

```json
{ "status": "ok" }
```

`GET /health` is retained as a compatibility alias.

### `POST /api/v1/analyze-blister`

Accepts `multipart/form-data`.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `file` | image upload | yes | One `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, or `.tiff` image by default |
| `save_artifacts` | boolean | no | Defaults to `false`; when `true`, saves result JSON and debug images |

Supported extensions are read from `configs/default.yaml` at `batch.supported_extensions`.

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

`POST /analyze-blister` is retained as a compatibility alias. New clients should use `/api/v1/analyze-blister`.

## Error Responses

All explicit API errors use this shape:

```json
{
  "code": "invalid_image",
  "message": "Uploaded file could not be decoded as an image.",
  "details": null
}
```

| HTTP status | Case |
| --- | --- |
| `400` | File extension and MIME are supported, but the image cannot be decoded |
| `415` | Unsupported extension or MIME type |
| `422` | Required multipart field is missing or invalid |
| `500` | Unexpected internal service failure |

## Artifact Handling

With `save_artifacts=false`, uploaded data is processed in a temporary directory and removed after the request.

With `save_artifacts=true`, files are stored under:

```text
data/output/api/<request-id>/
```

The API returns the pipeline artifact directory in `artifact_dir`.

## Test Plan

Run:

```bash
pytest
```

Focused API tests:

```bash
pytest tests/api
```

Focused pipeline tests:

```bash
pytest tests/pipeline
```
