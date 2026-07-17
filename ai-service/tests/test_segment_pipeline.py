from pathlib import Path

import cv2
import numpy as np
import pytest

from fall_detection_ai.core.config import Settings
from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import PoseDetection, PoseTrack
from fall_detection_ai.schemas import PersonPrediction
from fall_detection_ai.services.segment_pipeline_service import SegmentPipeline
from fall_detection_ai.services.stream_state_service import StreamStateRegistry


class FakePoseEstimator:
    def __init__(self) -> None:
        self.calls = 0

    def predict_for_tracking(self, _frame: np.ndarray) -> list[PoseDetection]:
        self.calls += 1
        return [
            PoseDetection(
                bbox_xyxy=np.array([0.2, 0.1, 0.8, 0.9], dtype=np.float32),
                keypoints_xy=np.tile(np.array([[0.5, 0.5]], dtype=np.float32), (17, 1)),
                keypoint_confidence=np.full(17, 0.9, dtype=np.float32),
                confidence=0.95,
            )
        ]


class FakeTracker:
    def __init__(self) -> None:
        self.empty_frames = 0

    def update(self, detections, _frame):
        return [(1, detection) for detection in detections]

    def advance_empty(self, frames: int) -> None:
        self.empty_frames += frames

    def reset(self) -> None:
        pass


class TrackerFactory:
    def __init__(self) -> None:
        self.created: list[FakeTracker] = []

    def __call__(self) -> FakeTracker:
        tracker = FakeTracker()
        self.created.append(tracker)
        return tracker


class FakePredictionPipeline:
    def __init__(self, minimum_frames: int = 3) -> None:
        self.minimum_frames = minimum_frames
        self.tracks: list[PoseTrack] = []

    def predict_track(self, track: PoseTrack, _threshold: float):
        self.tracks.append(track)
        if track.observed_frames < self.minimum_frames:
            return None
        return PersonPrediction(
            track_id=track.track_id,
            first_seen_seconds=float(track.timestamps_seconds[0]),
            last_seen_seconds=float(track.timestamps_seconds[-1]),
            observed_frames=track.observed_frames,
            selected_frame_indices=track.source_frame_indices[-3:].tolist(),
            prediction="non_fall",
            fall_probability=0.1,
            fall_detected=False,
            preprocessing_ms=0.1,
            model_inference_ms=0.1,
        )


def _video_bytes(path: Path, frames: int = 10, fps: float = 10.0) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 64))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def _pipeline(tmp_path: Path, **setting_overrides):
    values = {
        "processing_fps": 10.0,
        "stream_rolling_window_seconds": 6.0,
        "stream_max_frames_per_track": 100,
        "stream_max_tracks": 8,
        "stream_track_retention_seconds": 3.0,
        "segment_max_frames": 50,
    }
    values.update(setting_overrides)
    settings = Settings(_env_file=None, **values)
    factory = TrackerFactory()
    registry = StreamStateRegistry(
        factory,
        state_ttl_seconds=30.0,
        gap_reset_seconds=3.0,
        timestamp_tolerance_seconds=0.05,
        max_active_states=8,
    )
    pose = FakePoseEstimator()
    predictor = FakePredictionPipeline()
    pipeline = SegmentPipeline(pose, registry, predictor, settings)
    video = _video_bytes(tmp_path / "segment.avi")
    return pipeline, pose, predictor, factory, video


def _predict(
    pipeline: SegmentPipeline,
    video: bytes,
    *,
    sequence: int,
    start: float,
    end: float,
    camera: str = "cam-1",
    stream: str = "stream-a",
):
    return pipeline.predict_segment(
        video,
        filename="segment.avi",
        camera_id=camera,
        stream_id=stream,
        sequence_number=sequence,
        segment_start_seconds=start,
        segment_end_seconds=end,
        sensitivity="medium",
    )


def test_consecutive_segments_only_infer_new_frames_and_reuse_timeline(tmp_path: Path) -> None:
    pipeline, pose, predictor, factory, video = _pipeline(tmp_path)

    first = _predict(pipeline, video, sequence=0, start=0.0, end=1.0)
    second = _predict(pipeline, video, sequence=1, start=1.0, end=2.0)

    assert pose.calls == 20
    assert len(factory.created) == 1
    assert first.reset_reason == "new_stream"
    assert second.reset_reason is None
    assert second.people_analyzed == 1
    assert predictor.tracks[-1].observed_frames == 20
    assert predictor.tracks[-1].timestamps_seconds[-1] == pytest.approx(1.9)


def test_duplicate_is_rejected_before_pose_inference(tmp_path: Path) -> None:
    pipeline, pose, _predictor, _factory, video = _pipeline(tmp_path)
    _predict(pipeline, video, sequence=0, start=0.0, end=1.0)

    with pytest.raises(AppError) as error:
        _predict(pipeline, video, sequence=0, start=0.0, end=1.0)

    assert error.value.code == "DUPLICATE_OR_OLD_SEGMENT"
    assert pose.calls == 10


def test_rolling_window_and_frame_cap_bound_memory(tmp_path: Path) -> None:
    pipeline, _pose, predictor, _factory, video = _pipeline(
        tmp_path,
        stream_rolling_window_seconds=1.0,
        stream_max_frames_per_track=8,
    )
    for sequence in range(3):
        _predict(
            pipeline,
            video,
            sequence=sequence,
            start=float(sequence),
            end=float(sequence + 1),
        )

    assert len(predictor.tracks[-1].timestamps_seconds) == 8
    assert predictor.tracks[-1].timestamps_seconds[0] >= 2.2 - 1e-5


def test_gap_and_stream_change_create_fresh_tracker_and_buffer(tmp_path: Path) -> None:
    pipeline, _pose, predictor, factory, video = _pipeline(tmp_path)
    _predict(pipeline, video, sequence=0, start=0.0, end=1.0)

    after_gap = _predict(pipeline, video, sequence=7, start=5.0, end=6.0)
    assert after_gap.reset_reason == "gap_exceeded"
    assert predictor.tracks[-1].observed_frames == 10

    restarted = _predict(
        pipeline,
        video,
        sequence=0,
        start=0.0,
        end=1.0,
        stream="stream-b",
    )
    assert restarted.reset_reason == "stream_changed"
    assert len(factory.created) == 3


def test_small_timestamp_gap_advances_tracker_without_reset(tmp_path: Path) -> None:
    pipeline, _pose, _predictor, factory, video = _pipeline(tmp_path)
    _predict(pipeline, video, sequence=0, start=0.0, end=1.0)
    response = _predict(pipeline, video, sequence=1, start=1.5, end=2.5)

    assert response.reset_reason is None
    assert factory.created[0].empty_frames == 5
