import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fall_detection_ai.main import app


@pytest.mark.performance
@pytest.mark.parametrize("tracker_backend", ["custom", "bytetrack"])
def test_real_video_pipeline_timing(tracker_backend: str) -> None:
    if os.getenv("RUN_PERFORMANCE_TESTS") != "1":
        pytest.skip("Set RUN_PERFORMANCE_TESTS=1 to run real-model benchmarks.")

    media_files = sorted((Path(__file__).parent / "media").glob("*.mp4"))
    if not media_files:
        pytest.skip("No MP4 file found in tests/media.")

    with TestClient(app) as client, media_files[0].open("rb") as video_file:
        response = client.post(
            "/api/v1/predictions/video",
            files={"file": (media_files[0].name, video_file, "video/mp4")},
            data={
                "sensitivity": "medium",
                "tracker_backend": tracker_backend,
            },
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["tracking_backend"] == tracker_backend
    assert payload["timing"]["api_total_ms"] > 0.0
    assert payload["timing"]["pose_tracking_ms"] > 0.0
    print(json.dumps(payload["timing"], indent=2))

    max_api_ms = os.getenv("MAX_PIPELINE_API_MS")
    if max_api_ms is not None:
        assert payload["timing"]["api_total_ms"] <= float(max_api_ms)
