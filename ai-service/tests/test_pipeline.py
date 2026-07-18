from pathlib import Path

import numpy as np
import pytest

from fall_detection_ai.core.config import Settings
from fall_detection_ai.domain.models import (
    PoseTrack,
    TrackingResult,
    TrackingTimingData,
    VideoMetadataData,
)
from fall_detection_ai.services.pipeline_service import FallDetectionPipeline


class FakeTrackingService:
    pose_model_available = True

    def __init__(self, tracks: list[PoseTrack]) -> None:
        self.tracks = tracks

    def track_video(self, _video_path: str | Path, backend=None) -> TrackingResult:
        return TrackingResult(
            metadata=VideoMetadataData(
                width=640,
                height=480,
                source_fps=30.0,
                processing_fps=30.0,
                duration_seconds=2.0,
                processed_frames=60,
            ),
            tracks=self.tracks,
            timing=TrackingTimingData(
                video_decode_ms=1.0,
                pose_tracking_ms=2.0,
                track_aggregation_ms=0.5,
                total_ms=3.5,
            ),
        )


class FakeClassifier:
    model_loaded = True
    scaler_loaded = True

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = iter(probabilities)
        self.last_features = None
        self.calls = 0

    def predict_probability(self, skeleton, dynamic_features) -> float:
        self.calls += 1
        assert skeleton.shape == (32, 17, 3)
        assert "motion_mean" in dynamic_features
        self.last_features = dynamic_features
        return next(self.probabilities)


def _track(track_id: int, x_offset: float) -> PoseTrack:
    frames = 40
    base = np.stack((np.linspace(0.35, 0.55, 17), np.linspace(0.2, 0.8, 17)), axis=1)
    xy = np.stack([base + np.array([x_offset, index * 0.001]) for index in range(frames)]).astype(
        np.float32
    )
    return PoseTrack(
        track_id=track_id,
        source_frame_indices=np.arange(frames, dtype=np.int32),
        timestamps_seconds=np.arange(frames, dtype=np.float32) / 30.0,
        xy=xy,
        confidence=np.full((frames, 17), 0.9, dtype=np.float32),
        observed=np.ones(frames, dtype=bool),
    )


def _fall_track(track_id: int, x_offset: float = 0.0) -> PoseTrack:
    frames = 45
    xy = np.zeros((frames, 17, 2), dtype=np.float32)
    for index in range(frames):
        progress = float(np.clip((index - 10) / 15.0, 0.0, 1.0))
        angle = np.radians(70.0 * progress)
        center = np.array([0.5 + x_offset, 0.35 + 0.25 * progress], dtype=np.float32)
        trunk = np.array([np.sin(angle), -np.cos(angle)], dtype=np.float32) * 0.20
        shoulder_center = center + trunk / 2.0
        hip_center = center - trunk / 2.0
        xy[index] = center
        xy[index, 5] = shoulder_center + np.array([-0.04, 0.0], dtype=np.float32)
        xy[index, 6] = shoulder_center + np.array([0.04, 0.0], dtype=np.float32)
        xy[index, 11] = hip_center + np.array([-0.04, 0.0], dtype=np.float32)
        xy[index, 12] = hip_center + np.array([0.04, 0.0], dtype=np.float32)
    return PoseTrack(
        track_id=track_id,
        source_frame_indices=np.arange(frames, dtype=np.int32),
        timestamps_seconds=np.arange(frames, dtype=np.float32) / 30.0,
        xy=xy,
        confidence=np.full((frames, 17), 0.9, dtype=np.float32),
        observed=np.ones(frames, dtype=bool),
    )


def test_pipeline_returns_independent_prediction_per_person() -> None:
    config = Settings(
        _env_file=None,
        minimum_track_frames=8,
        target_frames=32,
        processing_fps=30.0,
    )
    pipeline = FallDetectionPipeline(
        FakeTrackingService([_fall_track(1), _track(2, 0.2)]),
        FakeClassifier([0.8, 0.2]),
        config,
    )

    response = pipeline.predict_video(b"video", filename="two-people.mp4", sensitivity="medium")

    assert response.tracks_detected == 2
    assert response.people_analyzed == 2
    assert response.fall_detected is True
    assert response.people[0].track_id == 1
    assert response.people[0].fall_detected is True
    assert response.people[0].prediction == "fall"
    assert response.people[0].fall_probability == 0.8
    assert len(response.people[0].selected_frame_indices) == 32
    assert response.people[1].track_id == 2
    assert response.people[1].fall_detected is False
    assert response.people[1].prediction == "non_fall"
    assert response.people[1].fall_probability == 0.2
    assert response.tracking_backend == "bytetrack"
    assert response.timing.pose_tracking_ms == 2.0


def test_prediction_uses_track_timestamp_fps_instead_of_config_default() -> None:
    track = _track(1, 0.0)
    track.timestamps_seconds = np.arange(len(track.xy), dtype=np.float32) / 10.0
    classifier = FakeClassifier([0.2])
    config = Settings(
        _env_file=None,
        minimum_track_frames=8,
        target_frames=32,
        processing_fps=15.0,
    )
    pipeline = FallDetectionPipeline(FakeTrackingService([track]), classifier, config)

    pipeline.predict_video(b"video", filename="10fps.mp4", sensitivity="medium")

    assert classifier.last_features["assumed_fps"] == pytest.approx(10.0)


def test_face_only_track_is_returned_as_non_fall_without_model_inference() -> None:
    track = _track(1, 0.0)
    track.confidence[:] = 0.0
    track.confidence[:, :5] = 0.9
    classifier = FakeClassifier([])
    config = Settings(_env_file=None, minimum_track_frames=8, target_frames=32)
    pipeline = FallDetectionPipeline(FakeTrackingService([track]), classifier, config)

    response = pipeline.predict_video(b"video", filename="face-only.mp4", sensitivity="medium")

    assert response.people_analyzed == 1
    assert response.fall_detected is False
    assert response.people[0].prediction == "non_fall"
    assert response.people[0].fall_probability == 0.0
    assert response.people[0].selected_frame_indices == []
    assert classifier.calls == 0


def test_high_model_probability_without_fall_motion_is_non_fall() -> None:
    classifier = FakeClassifier([0.99])
    config = Settings(_env_file=None, minimum_track_frames=8, target_frames=32)
    pipeline = FallDetectionPipeline(
        FakeTrackingService([_track(1, 0.0)]),
        classifier,
        config,
    )

    response = pipeline.predict_video(b"video", filename="standing.mp4", sensitivity="medium")

    assert response.fall_detected is False
    assert response.people[0].prediction == "non_fall"
    assert response.people[0].fall_probability == 0.99
    assert classifier.calls == 1
