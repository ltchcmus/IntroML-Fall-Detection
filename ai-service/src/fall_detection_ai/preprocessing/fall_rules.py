from dataclasses import dataclass
from math import ceil

import numpy as np

from fall_detection_ai.preprocessing.normalization import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)


@dataclass(frozen=True)
class PoseQualityResult:
    torso_visible_ratio: float
    median_visible_keypoints: float
    sufficient: bool


@dataclass(frozen=True)
class FallMotionResult:
    max_center_drop_torso_lengths: float
    max_downward_speed_torso_lengths_per_second: float
    trunk_angle_change_degrees: float
    final_trunk_angle_degrees: float
    final_center_drop_torso_lengths: float
    confirmed: bool


def assess_pose_quality(
    confidence: np.ndarray,
    *,
    confidence_threshold: float,
    min_torso_visible_ratio: float,
    min_median_visible_keypoints: int,
) -> PoseQualityResult:
    if confidence.ndim != 2 or confidence.shape[1] < 17 or confidence.shape[0] == 0:
        return PoseQualityResult(0.0, 0.0, False)

    valid = confidence >= confidence_threshold
    shoulder_visible = valid[:, [LEFT_SHOULDER, RIGHT_SHOULDER]].any(axis=1)
    hip_visible = valid[:, [LEFT_HIP, RIGHT_HIP]].any(axis=1)
    torso_visible_ratio = float(np.mean(shoulder_visible & hip_visible))
    median_visible_keypoints = float(np.median(valid.sum(axis=1)))
    sufficient = (
        torso_visible_ratio >= min_torso_visible_ratio
        and median_visible_keypoints >= min_median_visible_keypoints
    )
    return PoseQualityResult(
        torso_visible_ratio=torso_visible_ratio,
        median_visible_keypoints=median_visible_keypoints,
        sufficient=sufficient,
    )


def assess_fall_motion(
    xy: np.ndarray,
    confidence: np.ndarray,
    timestamps_seconds: np.ndarray,
    *,
    confidence_threshold: float,
    max_drop_duration_seconds: float,
    min_center_drop_torso_lengths: float,
    min_downward_speed_torso_lengths_per_second: float,
    min_trunk_angle_change_degrees: float,
    min_final_trunk_angle_degrees: float,
    min_final_center_drop_torso_lengths: float,
    endpoint_window_ratio: float,
) -> FallMotionResult:
    centers_y: list[float] = []
    trunk_angles: list[float] = []
    torso_lengths: list[float] = []
    valid_timestamps: list[float] = []

    for frame_xy, frame_confidence, timestamp in zip(
        xy,
        confidence,
        timestamps_seconds,
        strict=True,
    ):
        shoulder_valid = frame_confidence[[LEFT_SHOULDER, RIGHT_SHOULDER]] >= confidence_threshold
        hip_valid = frame_confidence[[LEFT_HIP, RIGHT_HIP]] >= confidence_threshold
        if not shoulder_valid.any() or not hip_valid.any():
            continue

        shoulders = frame_xy[[LEFT_SHOULDER, RIGHT_SHOULDER]][shoulder_valid]
        hips = frame_xy[[LEFT_HIP, RIGHT_HIP]][hip_valid]
        shoulder_center = shoulders.mean(axis=0)
        hip_center = hips.mean(axis=0)
        trunk_vector = shoulder_center - hip_center
        torso_length = float(np.linalg.norm(trunk_vector))
        if torso_length <= 1e-6:
            continue

        body_center = (shoulder_center + hip_center) / 2.0
        angle = float(
            np.degrees(
                np.arctan2(abs(float(trunk_vector[0])), abs(float(trunk_vector[1])) + 1e-6)
            )
        )
        centers_y.append(float(body_center[1]))
        trunk_angles.append(angle)
        torso_lengths.append(torso_length)
        valid_timestamps.append(float(timestamp))

    if len(centers_y) < 3:
        return FallMotionResult(0.0, 0.0, 0.0, 0.0, 0.0, False)

    scale = max(float(np.median(torso_lengths)), 1e-6)
    center_y = _moving_average(np.asarray(centers_y, dtype=np.float32), window=3) / scale
    trunk_angle = _moving_average(np.asarray(trunk_angles, dtype=np.float32), window=3)
    timestamps = np.asarray(valid_timestamps, dtype=np.float64)

    max_drop = 0.0
    max_downward_speed = 0.0
    rapid_drop_confirmed = False
    for start in range(len(center_y) - 1):
        elapsed = timestamps[start + 1 :] - timestamps[start]
        eligible = (elapsed > 1e-6) & (elapsed <= max_drop_duration_seconds)
        if not eligible.any():
            continue
        drops = center_y[start + 1 :] - center_y[start]
        speeds = np.divide(drops, elapsed, out=np.zeros_like(drops), where=elapsed > 1e-6)
        eligible_drops = drops[eligible]
        eligible_speeds = speeds[eligible]
        max_drop = max(max_drop, float(np.max(eligible_drops)))
        max_downward_speed = max(max_downward_speed, float(np.max(eligible_speeds)))
        if np.any(
            (eligible_drops >= min_center_drop_torso_lengths)
            & (eligible_speeds >= min_downward_speed_torso_lengths_per_second)
        ):
            rapid_drop_confirmed = True

    endpoint_frames = max(1, ceil(len(center_y) * endpoint_window_ratio))
    baseline_center_y = float(np.median(center_y[:endpoint_frames]))
    final_center_y = float(np.median(center_y[-endpoint_frames:]))
    final_center_drop = final_center_y - baseline_center_y
    trunk_angle_change = float(np.max(trunk_angle) - np.min(trunk_angle))
    final_trunk_angle = float(np.median(trunk_angle[-endpoint_frames:]))

    final_posture_confirmed = (
        final_trunk_angle >= min_final_trunk_angle_degrees
        or final_center_drop >= min_final_center_drop_torso_lengths
    )
    confirmed = (
        rapid_drop_confirmed
        and trunk_angle_change >= min_trunk_angle_change_degrees
        and final_posture_confirmed
    )
    return FallMotionResult(
        max_center_drop_torso_lengths=max_drop,
        max_downward_speed_torso_lengths_per_second=max_downward_speed,
        trunk_angle_change_degrees=trunk_angle_change,
        final_trunk_angle_degrees=final_trunk_angle,
        final_center_drop_torso_lengths=final_center_drop,
        confirmed=confirmed,
    )


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.astype(np.float32, copy=True)
    left = window // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)
