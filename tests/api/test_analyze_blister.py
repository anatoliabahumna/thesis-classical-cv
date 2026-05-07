from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from blister_analysis import config as config_module
from blister_analysis.api.app import create_app


def make_client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setattr(config_module, "API_OUTPUT_ROOT", tmp_path / "api-output")
    return TestClient(create_app())


def synthetic_blister_png() -> bytes:
    image = np.full((260, 380, 3), 232, dtype=np.uint8)
    cv2.rectangle(image, (36, 36), (344, 224), (205, 210, 198), thickness=-1)
    centers = [(96, 92), (166, 92), (236, 92), (306, 92), (96, 168), (166, 168), (236, 168), (306, 168)]
    for index, center in enumerate(centers):
        color = (90, 95, 86) if index not in {2, 6} else (224, 226, 220)
        cv2.circle(image, center, 24, color, thickness=-1)
        cv2.circle(image, center, 27, (128, 136, 122), thickness=2)

    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_health_docs_and_openapi(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/").status_code == 200


def test_missing_upload_returns_422(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    response = client.post("/api/v1/analyze-blister")

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_unsupported_extension_returns_415(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/analyze-blister",
        files={"file": ("sample.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_image_type"


def test_corrupt_image_returns_400(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/analyze-blister",
        files={"file": ("sample.png", b"not an encoded image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_image"


def test_valid_image_returns_required_fields_without_artifacts(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/analyze-blister",
        data={"save_artifacts": "false"},
        files={"file": ("sample.png", synthetic_blister_png(), "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "status",
        "pills_present",
        "pills_missing",
        "warnings",
        "timing_ms",
        "detection_method",
        "regions_detected",
        "low_confidence_regions",
        "artifacts_saved",
        "artifact_dir",
    }
    assert payload["artifacts_saved"] is False
    assert payload["artifact_dir"] is None
    assert isinstance(payload["timing_ms"]["total"], float)


def test_valid_image_can_save_artifacts(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)

    response = client.post(
        "/api/v1/analyze-blister",
        data={"save_artifacts": "true"},
        files={"file": ("sample.png", synthetic_blister_png(), "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["artifacts_saved"] is True
    assert payload["artifact_dir"]
    assert Path(payload["artifact_dir"]).is_dir()
    assert (tmp_path / "api-output").exists()
