import numpy as np

from fall_detection_ai.domain.models import PoseDetection
from fall_detection_ai.tracking.bytetrack_adapter import ByteTrackAdapter


def _detection(x1: float, x2: float) -> PoseDetection:
    return PoseDetection(
        bbox_xyxy=np.array([x1, 0.1, x2, 0.9], dtype=np.float32),
        keypoints_xy=np.tile(np.array([[(x1 + x2) / 2.0, 0.5]], dtype=np.float32), (17, 1)),
        keypoint_confidence=np.full(17, 0.9, dtype=np.float32),
        confidence=0.95,
    )


def test_bytetrack_instances_keep_independent_id_counters() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first = ByteTrackAdapter("bytetrack.yaml")
    second = ByteTrackAdapter("bytetrack.yaml")
    left = _detection(0.1, 0.3)

    first_output = first.update([left], frame)
    second_output = second.update([left], frame)

    assert first_output == [(1, left)]
    assert second_output == [(1, left)]

    right = _detection(0.7, 0.9)
    first.update([left, right], frame)
    output = first.update([left, right], frame)

    assert [track_id for track_id, _ in output] == [1, 2]
    assert len({track_id for track_id, _ in output}) == 2
