from pathlib import Path

import cv2
import numpy as np

from fall_detection_ai.domain.models import PoseDetection
from fall_detection_ai.services.pose_tracking_service import PoseTrackingService
from fall_detection_ai.tracking.multi_person_tracker import TrackerConfig


class FakePoseEstimator:
    available = True

    def __init__(self) -> None:
        self.frame_index = 0

    def predict(self, _frame: np.ndarray) -> list[PoseDetection]:
        left = _detection(0.1 + self.frame_index * 0.01, 0.3 + self.frame_index * 0.01)
        right = _detection(0.7 - self.frame_index * 0.01, 0.9 - self.frame_index * 0.01)
        self.frame_index += 1
        return [left, right] if self.frame_index % 2 else [right, left]

    def predict_for_tracking(self, frame: np.ndarray) -> list[PoseDetection]:
        return self.predict(frame)


class FakeByteTracker:
    def update(
        self, detections: list[PoseDetection], _frame: np.ndarray
    ) -> list[tuple[int, PoseDetection]]:
        return [(index + 10, detection) for index, detection in enumerate(detections)]

    def advance_empty(self, _frames: int) -> None:
        pass

    def reset(self) -> None:
        pass


def _detection(x1: float, x2: float) -> PoseDetection:
    center = (x1 + x2) / 2.0
    return PoseDetection(
        bbox_xyxy=np.array([x1, 0.2, x2, 0.8], dtype=np.float32),
        keypoints_xy=np.tile(np.array([[center, 0.5]], dtype=np.float32), (17, 1)),
        keypoint_confidence=np.full(17, 0.9, dtype=np.float32),
        confidence=0.95,
    )


def _write_video(path: Path, num_frames: int = 5) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
    assert writer.isOpened()
    for _ in range(num_frames):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()


def test_service_builds_one_skeleton_timeline_per_person(tmp_path: Path) -> None:
    video_path = tmp_path / "people.avi"
    _write_video(video_path)
    service = PoseTrackingService(
        FakePoseEstimator(),
        TrackerConfig(),
        target_fps=10.0,
        tracking_backend="custom",
        bytetrack_config="bytetrack.yaml",
    )

    result = service.track_video(video_path)

    assert len(result.tracks) == 2
    assert [track.track_id for track in result.tracks] == [1, 2]
    assert all(track.xy.shape == (5, 17, 2) for track in result.tracks)
    assert all(track.observed_frames == 5 for track in result.tracks)
    assert result.timing.pose_tracking_ms > 0.0


def test_service_accepts_bytetrack_backend(tmp_path: Path) -> None:
    video_path = tmp_path / "people.avi"
    _write_video(video_path)
    service = PoseTrackingService(
        FakePoseEstimator(),
        TrackerConfig(),
        target_fps=10.0,
        tracking_backend="bytetrack",
        bytetrack_config="bytetrack.yaml",
        bytetrack_factory=FakeByteTracker,
    )

    result = service.track_video(video_path)

    assert [track.track_id for track in result.tracks] == [10, 11]
    assert all(track.observed_frames == 5 for track in result.tracks)
