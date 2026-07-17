import numpy as np

from fall_detection_ai.preprocessing.normalization import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)


def extract_dynamic_features(
    xy: np.ndarray,
    confidence: np.ndarray,
    *,
    confidence_threshold: float,
    smoothing_window: int,
    fps: float,
    use_fps_for_derivatives: bool,
) -> dict[str, float]:
    """Port the notebook's full-sequence dynamic feature extraction."""
    num_frames = xy.shape[0]
    if num_frames == 0:
        raise ValueError("Cannot extract features from an empty sequence.")

    dt = 1.0 / fps if use_fps_for_derivatives else 1.0
    xy_interpolated = interpolate_low_confidence(xy, confidence, confidence_threshold)
    xy_smoothed = _smooth_xy(xy_interpolated, smoothing_window)

    motion = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 2:
        displacement = np.linalg.norm(np.diff(xy_smoothed, axis=0), axis=2)
        valid_pairs = (confidence[1:] >= confidence_threshold) & (
            confidence[:-1] >= confidence_threshold
        )
        for index, valid in enumerate(valid_pairs):
            motion[index + 1] = float(
                displacement[index, valid].mean() if valid.any() else displacement[index].mean()
            )

    velocity = motion / dt
    acceleration = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 3:
        acceleration[2:] = np.abs(np.diff(velocity))[1:] / dt

    center = np.stack(
        [
            _robust_body_center(frame_xy, frame_conf, confidence_threshold)
            for frame_xy, frame_conf in zip(xy_smoothed, confidence, strict=True)
        ]
    )
    center_speed = np.zeros(num_frames, dtype=np.float32)
    center_vx = np.zeros(num_frames, dtype=np.float32)
    center_vy = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 2:
        delta = np.diff(center, axis=0)
        center_speed[1:] = np.linalg.norm(delta, axis=1) / dt
        center_vx[1:] = delta[:, 0] / dt
        center_vy[1:] = delta[:, 1] / dt

    center_acceleration = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 3:
        center_acceleration[2:] = np.abs(np.diff(center_speed))[1:] / dt

    center_y = center[:, 1]
    trunk_angle = _trunk_angle(xy_smoothed)
    trunk_angle_velocity = np.zeros(num_frames, dtype=np.float32)
    if num_frames >= 2:
        trunk_angle_velocity[1:] = np.abs(np.diff(trunk_angle)) / dt

    bbox_width, bbox_height, aspect_ratio = _bbox_series(
        xy_smoothed, confidence, confidence_threshold
    )
    mean_confidence = confidence.mean(axis=1).astype(np.float32)
    missing_rate = (confidence < confidence_threshold).mean(axis=1).astype(np.float32)
    jitter = np.linalg.norm(xy_interpolated - xy_smoothed, axis=2).mean(axis=1)

    features: dict[str, float] = {
        "num_frames": float(num_frames),
        "time_unit_is_second": float(use_fps_for_derivatives),
        "assumed_fps": float(fps),
    }
    _add_stats(features, "motion", motion, include_peak=True)
    _add_stats(features, "velocity", velocity, include_peak=True)
    _add_stats(features, "acceleration", acceleration, include_peak=True)
    _add_stats(features, "center_speed", center_speed, include_peak=True)
    _add_stats(features, "center_acceleration", center_acceleration, include_peak=True)
    _add_stats(features, "center_vx", center_vx)
    _add_stats(features, "center_vy", center_vy)
    _add_stats(features, "center_y", center_y)
    features["center_y_drop"] = _max_downward_drop(center_y)
    features["center_y_net_change"] = float(center_y[-1] - center_y[0])
    features["center_y_drop_rate"] = features["center_y_drop"] / max(num_frames - 1, 1)
    _add_stats(features, "trunk_angle", trunk_angle)
    _add_stats(features, "trunk_angle_velocity", trunk_angle_velocity)
    features["trunk_angle_change"] = float(trunk_angle.max() - trunk_angle.min())
    features["trunk_angle_peak_ratio"] = _peak_ratio(trunk_angle)
    features["trunk_angle_velocity_peak_ratio"] = _peak_ratio(trunk_angle_velocity)
    _add_stats(features, "bbox_width", bbox_width)
    _add_stats(features, "bbox_height", bbox_height)
    _add_stats(features, "aspect_ratio", aspect_ratio)
    features["height_drop"] = _max_decrease(bbox_height)
    features["aspect_ratio_drop"] = _max_decrease(aspect_ratio)
    _add_stats(features, "confidence", mean_confidence)
    features["confidence_drop"] = float(mean_confidence.max() - mean_confidence.min())
    features["low_conf_ratio"] = float(np.mean(mean_confidence < confidence_threshold))
    _add_stats(features, "missing_rate", missing_rate)
    _add_stats(features, "jitter", jitter, include_peak=True)
    return features


def interpolate_low_confidence(
    xy: np.ndarray, confidence: np.ndarray, threshold: float
) -> np.ndarray:
    output = xy.copy().astype(np.float32)
    timeline = np.arange(xy.shape[0])
    for joint in range(xy.shape[1]):
        valid = confidence[:, joint] >= threshold
        if not valid.any():
            continue
        for coordinate in range(2):
            values = output[:, joint, coordinate]
            if valid.sum() == 1:
                values[~valid] = values[valid][0]
            else:
                values[~valid] = np.interp(timeline[~valid], timeline[valid], values[valid])
    return output


def _smooth_xy(xy: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or xy.shape[0] <= 2:
        return xy.astype(np.float32)
    output = np.empty_like(xy, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    left = window // 2
    right = window - 1 - left
    for joint in range(xy.shape[1]):
        for coordinate in range(2):
            padded = np.pad(xy[:, joint, coordinate], (left, right), mode="edge")
            output[:, joint, coordinate] = np.convolve(padded, kernel, mode="valid")
    return output


def _robust_body_center(xy: np.ndarray, confidence: np.ndarray, threshold: float) -> np.ndarray:
    core = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
    core_valid = confidence[core] >= threshold
    if core_valid.sum() >= 2:
        return xy[core][core_valid].mean(axis=0)
    valid = confidence >= threshold
    return xy[valid].mean(axis=0) if valid.any() else xy.mean(axis=0)


def _trunk_angle(xy: np.ndarray) -> np.ndarray:
    shoulder = xy[:, [LEFT_SHOULDER, RIGHT_SHOULDER]].mean(axis=1)
    hip = xy[:, [LEFT_HIP, RIGHT_HIP]].mean(axis=1)
    vector = shoulder - hip
    return np.degrees(np.arctan2(np.abs(vector[:, 0]), np.abs(vector[:, 1]) + 1e-6)).astype(
        np.float32
    )


def _bbox_series(
    xy: np.ndarray, confidence: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = np.zeros(xy.shape[0], dtype=np.float32)
    height = np.zeros(xy.shape[0], dtype=np.float32)
    for index in range(xy.shape[0]):
        valid = confidence[index] >= threshold
        points = xy[index, valid] if valid.any() else xy[index]
        extent = points.max(axis=0) - points.min(axis=0)
        width[index] = max(float(extent[0]), 1e-6)
        height[index] = max(float(extent[1]), 1e-6)
    return width, height, height / width


def _add_stats(
    output: dict[str, float],
    prefix: str,
    values: np.ndarray,
    *,
    include_peak: bool = False,
) -> None:
    minimum = float(values.min())
    maximum = float(values.max())
    output.update(
        {
            f"{prefix}_mean": float(values.mean()),
            f"{prefix}_std": float(values.std()),
            f"{prefix}_min": minimum,
            f"{prefix}_max": maximum,
            f"{prefix}_range": maximum - minimum,
        }
    )
    if include_peak:
        output[f"{prefix}_peak_ratio"] = _peak_ratio(values)


def _peak_ratio(values: np.ndarray) -> float:
    return float(np.argmax(values) / (len(values) - 1)) if len(values) > 1 else 0.0


def _max_downward_drop(values: np.ndarray) -> float:
    return float(np.max(values - np.minimum.accumulate(values)))


def _max_decrease(values: np.ndarray) -> float:
    return float(np.max(np.maximum.accumulate(values) - values))
