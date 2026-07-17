import numpy as np

from fall_detection_ai.domain.models import TrackedPose
from fall_detection_ai.visualization import draw_tracked_poses


def test_draw_tracked_poses_changes_frame_without_resizing() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    observation = TrackedPose(
        track_id=1,
        source_frame_index=0,
        timestamp_seconds=0.0,
        bbox_xyxy=np.array([0.2, 0.1, 0.8, 0.9], dtype=np.float32),
        xy=np.tile(np.array([[0.5, 0.5]], dtype=np.float32), (17, 1)),
        confidence=np.ones(17, dtype=np.float32),
    )

    output = draw_tracked_poses(frame, [observation])

    assert output.shape == frame.shape
    assert int(output.sum()) > 0
    assert int(frame.sum()) == 0
