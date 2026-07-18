from types import SimpleNamespace

from fastapi.testclient import TestClient

from fall_detection_ai.api.dependencies import get_pipeline_service, get_segment_pipeline
from fall_detection_ai.core.config import settings
from fall_detection_ai.main import app
from fall_detection_ai.schemas import SegmentPredictionResponse, VideoPredictionResponse


class FakePipeline:
    classifier = SimpleNamespace(
        model_loaded=True,
        scaler_loaded=True,
        expected_feature_dim=101,
        checkpoint_metadata={"best_epoch": 12, "best_val_f1_fall": 0.99},
    )
    tracking_service = SimpleNamespace(pose_model_available=True)

    def predict_video(self, _video_bytes, *, filename, sensitivity, tracking_backend=None):
        return VideoPredictionResponse.model_validate(
            {
                "request_id": "test-request",
                "tracking_backend": tracking_backend or "bytetrack",
                "sensitivity_used": sensitivity,
                "threshold_used": 0.5,
                "fall_detected": False,
                "tracks_detected": 0,
                "people_analyzed": 0,
                "metadata": {
                    "filename": filename,
                    "width": 640,
                    "height": 480,
                    "source_fps": 30.0,
                    "processing_fps": 30.0,
                    "duration_seconds": 1.0,
                    "processed_frames": 30,
                },
                "people": [],
                "timing": {
                    "upload_read_ms": 0.0,
                    "video_decode_ms": 1.0,
                    "pose_tracking_ms": 2.0,
                    "track_aggregation_ms": 0.1,
                    "preprocessing_ms": 0.0,
                    "model_inference_ms": 0.0,
                    "pipeline_ms": 3.1,
                    "api_total_ms": 3.1,
                },
            }
        )


class FakeSegmentPipeline:
    def predict_segment(self, _video_bytes, **values):
        return SegmentPredictionResponse.model_validate(
            {
                "request_id": "segment-request",
                "camera_id": values["camera_id"],
                "stream_id": values["stream_id"],
                "sequence_number": values["sequence_number"],
                "segment_start_seconds": values["segment_start_seconds"],
                "segment_end_seconds": values["segment_end_seconds"],
                "state_reset": True,
                "reset_reason": "new_stream",
                "sensitivity_used": values["sensitivity"],
                "threshold_used": 0.5,
                "fall_detected": False,
                "tracks_active": 0,
                "people_analyzed": 0,
                "metadata": {
                    "filename": values["filename"],
                    "width": 640,
                    "height": 480,
                    "source_fps": 15.0,
                    "processing_fps": 15.0,
                    "duration_seconds": 2.0,
                    "decoded_frames": 30,
                    "processed_frames": 30,
                },
                "people": [],
                "timing": {
                    "upload_read_ms": 0.0,
                    "video_decode_ms": 1.0,
                    "pose_tracking_ms": 2.0,
                    "track_aggregation_ms": 0.1,
                    "preprocessing_ms": 0.0,
                    "model_inference_ms": 0.0,
                    "pipeline_ms": 3.1,
                    "api_total_ms": 3.1,
                },
            }
        )


def _client() -> TestClient:
    app.dependency_overrides[get_pipeline_service] = lambda: FakePipeline()
    app.dependency_overrides[get_segment_pipeline] = lambda: FakeSegmentPipeline()
    return TestClient(app)


def test_health() -> None:
    with _client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "classifier_loaded": True,
        "pose_model_available": True,
        "scaler_loaded": True,
    }


def test_model_info_exposes_pipeline_contract() -> None:
    with _client() as client:
        response = client.get("/api/v1/model")

    assert response.status_code == 200
    payload = response.json()
    assert payload["skeleton_shape"] == [32, 17, 3]
    assert payload["model_version"] == settings.model_path.parent.name
    assert payload["architecture"] == settings.model_architecture
    assert payload["dynamic_feature_dim"] == 101
    assert payload["pose_input_size"] == settings.pose_input_size
    assert payload["sampling_strategy"] == "hybrid"
    assert payload["default_tracking_backend"] == "bytetrack"
    assert payload["supported_tracking_backends"] == ["custom", "bytetrack"]
    assert "window_seconds" not in payload
    assert "prediction_interval_seconds" not in payload


def test_predict_video_accepts_multipart_upload() -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/predictions/video",
            files={"file": ("sample.mp4", b"fake-video", "video/mp4")},
            data={"sensitivity": "medium"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == "test-request"
    assert payload["metadata"]["filename"] == "sample.mp4"
    assert payload["people"] == []
    assert payload["tracking_backend"] == "bytetrack"
    assert payload["timing"]["api_total_ms"] >= payload["timing"]["pipeline_ms"]


def test_predict_segment_accepts_stateful_contract() -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/predictions/segment",
            files={"file": ("segment.mp4", b"fake-video", "video/mp4")},
            data={
                "camera_id": "lobby",
                "stream_id": "boot-1",
                "sequence_number": "0",
                "segment_start_seconds": "0",
                "segment_end_seconds": "2",
                "sensitivity": "medium",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["camera_id"] == "lobby"
    assert payload["stream_id"] == "boot-1"
    assert payload["reset_reason"] == "new_stream"
