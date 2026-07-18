import numpy as np

from fall_detection_ai.preprocessing.fall_rules import assess_fall_motion, assess_pose_quality


def test_pose_quality_requires_forty_percent_torso_and_six_median_keypoints() -> None:
    confidence = np.zeros((10, 17), dtype=np.float32)
    confidence[:, :6] = 0.9
    confidence[:4, 11] = 0.9

    accepted = assess_pose_quality(
        confidence,
        confidence_threshold=0.2,
        min_torso_visible_ratio=0.4,
        min_median_visible_keypoints=6,
    )
    confidence[3, 11] = 0.0
    rejected = assess_pose_quality(
        confidence,
        confidence_threshold=0.2,
        min_torso_visible_ratio=0.4,
        min_median_visible_keypoints=6,
    )

    assert accepted.torso_visible_ratio == 0.4
    assert accepted.median_visible_keypoints >= 6
    assert accepted.sufficient is True
    assert rejected.torso_visible_ratio == 0.3
    assert rejected.sufficient is False


def test_fall_motion_accepts_low_ending_without_horizontal_final_pose() -> None:
    frames = 45
    xy = np.zeros((frames, 17, 2), dtype=np.float32)
    for index in range(frames):
        progress = float(np.clip((index - 10) / 15.0, 0.0, 1.0))
        angle = np.radians(30.0 * np.sin(np.pi * progress))
        center = np.array([0.5, 0.35 + 0.25 * progress], dtype=np.float32)
        trunk = np.array([np.sin(angle), -np.cos(angle)], dtype=np.float32) * 0.20
        xy[index] = center
        xy[index, [5, 6]] = center + trunk / 2.0
        xy[index, [11, 12]] = center - trunk / 2.0

    result = assess_fall_motion(
        xy,
        np.full((frames, 17), 0.9, dtype=np.float32),
        np.arange(frames, dtype=np.float32) / 30.0,
        confidence_threshold=0.2,
        max_drop_duration_seconds=2.0,
        min_center_drop_torso_lengths=0.45,
        min_downward_speed_torso_lengths_per_second=0.35,
        min_trunk_angle_change_degrees=20.0,
        min_final_trunk_angle_degrees=40.0,
        min_final_center_drop_torso_lengths=0.25,
        endpoint_window_ratio=0.25,
    )

    assert result.max_center_drop_torso_lengths >= 0.45
    assert result.max_downward_speed_torso_lengths_per_second >= 0.35
    assert result.trunk_angle_change_degrees >= 20.0
    assert result.final_trunk_angle_degrees < 40.0
    assert result.final_center_drop_torso_lengths >= 0.25
    assert result.confirmed is True
