import numpy as np

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12


def body_normalize(
    xy: np.ndarray,
    confidence: np.ndarray,
    confidence_threshold: float,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Center a sequence on the hips and scale it by median torso length."""
    _validate_pose_sequence(xy, confidence)
    scale = _sequence_scale(xy, confidence, confidence_threshold, epsilon)
    normalized = np.zeros_like(xy, dtype=np.float32)

    for frame_index in range(xy.shape[0]):
        hip_confidence = confidence[frame_index, [LEFT_HIP, RIGHT_HIP]]
        if float(hip_confidence.mean()) >= confidence_threshold:
            center = xy[frame_index, [LEFT_HIP, RIGHT_HIP]].mean(axis=0)
        else:
            valid = confidence[frame_index] >= confidence_threshold
            center = (
                xy[frame_index, valid].mean(axis=0) if valid.any() else xy[frame_index].mean(axis=0)
            )
        normalized[frame_index] = (xy[frame_index] - center) / scale

    return normalized


def _sequence_scale(
    xy: np.ndarray,
    confidence: np.ndarray,
    confidence_threshold: float,
    epsilon: float,
) -> float:
    core = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
    torso_lengths: list[float] = []

    for frame_index in range(xy.shape[0]):
        if float(confidence[frame_index, core].mean()) < confidence_threshold:
            continue
        shoulder_center = xy[frame_index, [LEFT_SHOULDER, RIGHT_SHOULDER]].mean(axis=0)
        hip_center = xy[frame_index, [LEFT_HIP, RIGHT_HIP]].mean(axis=0)
        length = float(np.linalg.norm(shoulder_center - hip_center))
        if length > epsilon:
            torso_lengths.append(length)

    if torso_lengths:
        return max(float(np.median(torso_lengths)), epsilon)

    valid_points = xy[confidence >= confidence_threshold]
    if valid_points.size:
        center = valid_points.mean(axis=0)
        return max(float(np.linalg.norm(valid_points - center, axis=1).mean()), epsilon)
    return 1.0


def _validate_pose_sequence(xy: np.ndarray, confidence: np.ndarray) -> None:
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"xy must have shape (frames, keypoints, 2), got {xy.shape}")
    if confidence.shape != xy.shape[:2]:
        raise ValueError(f"confidence must have shape {xy.shape[:2]}, got {confidence.shape}")
