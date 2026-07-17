import numpy as np

from fall_detection_ai.domain.models import PoseDetection
from fall_detection_ai.tracking.multi_person_tracker import MultiPersonTracker, TrackerConfig


def _detection(x1: float, x2: float) -> PoseDetection:
    center = (x1 + x2) / 2.0
    keypoints = np.tile(np.array([[center, 0.5]], dtype=np.float32), (17, 1))
    return PoseDetection(
        bbox_xyxy=np.array([x1, 0.2, x2, 0.8], dtype=np.float32),
        keypoints_xy=keypoints,
        keypoint_confidence=np.full(17, 0.9, dtype=np.float32),
        confidence=0.95,
    )


def test_tracker_keeps_ids_when_detection_order_changes() -> None:
    tracker = MultiPersonTracker(TrackerConfig())
    first = tracker.update([_detection(0.1, 0.3), _detection(0.7, 0.9)])
    second = tracker.update([_detection(0.68, 0.88), _detection(0.12, 0.32)])

    assert [track_id for track_id, _ in first] == [1, 2]
    centers_by_id = {
        track_id: float(detection.bbox_xyxy[[0, 2]].mean()) for track_id, detection in second
    }
    assert centers_by_id[1] < 0.5
    assert centers_by_id[2] > 0.5


def test_tracker_survives_short_occlusion() -> None:
    tracker = MultiPersonTracker(TrackerConfig(max_missing_frames=2))
    tracker.update([_detection(0.1, 0.3)])
    tracker.update([])
    tracker.update([])
    result = tracker.update([_detection(0.12, 0.32)])

    assert result[0][0] == 1
