from dataclasses import dataclass
from typing import Literal

import numpy as np

from fall_detection_ai.domain.models import SampledSequence


@dataclass(frozen=True)
class SamplingConfig:
    target_frames: int = 32
    strategy: Literal["hybrid", "uniform"] = "hybrid"
    motion_weight: float = 0.55
    quality_weight: float = 0.45


def sample_sequence(
    xy: np.ndarray,
    confidence: np.ndarray,
    config: SamplingConfig,
) -> SampledSequence:
    """Create a fixed-length, label-agnostic sequence for inference."""
    if xy.shape[0] == 0:
        raise ValueError("Cannot sample an empty pose sequence.")
    if config.target_frames <= 0:
        raise ValueError("target_frames must be positive.")

    num_frames = xy.shape[0]
    if num_frames < config.target_frames:
        return _interpolate_sequence(xy, confidence, config.target_frames)

    if config.strategy == "uniform":
        selected = np.rint(np.linspace(0, num_frames - 1, config.target_frames)).astype(np.int32)
    else:
        selected = _hybrid_indices(xy, confidence, config)

    return SampledSequence(
        xy=xy[selected].astype(np.float32),
        confidence=confidence[selected].astype(np.float32),
        selected_indices=selected,
        timeline_positions=selected.astype(np.float32),
        interpolated=False,
    )


def _hybrid_indices(
    xy: np.ndarray,
    confidence: np.ndarray,
    config: SamplingConfig,
) -> np.ndarray:
    num_frames = xy.shape[0]
    motion = np.zeros(num_frames, dtype=np.float32)
    if num_frames > 1:
        motion[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=2).mean(axis=1)

    score = config.motion_weight * _normalize_01(motion) + config.quality_weight * confidence.mean(
        axis=1
    )
    boundaries = np.linspace(0, num_frames, config.target_frames + 1, dtype=np.int32)
    selected: list[int] = []
    for index in range(config.target_frames):
        start = int(boundaries[index])
        end = max(start + 1, int(boundaries[index + 1]))
        bucket = np.arange(start, min(end, num_frames), dtype=np.int32)
        selected.append(int(bucket[np.argmax(score[bucket])]))
    return np.asarray(selected, dtype=np.int32)


def _interpolate_sequence(
    xy: np.ndarray,
    confidence: np.ndarray,
    target_frames: int,
) -> SampledSequence:
    num_frames, num_keypoints, _ = xy.shape
    old_t = np.arange(num_frames, dtype=np.float32)
    new_t = np.linspace(0.0, float(num_frames - 1), target_frames, dtype=np.float32)
    out_xy = np.empty((target_frames, num_keypoints, 2), dtype=np.float32)
    out_confidence = np.empty((target_frames, num_keypoints), dtype=np.float32)

    for joint in range(num_keypoints):
        out_xy[:, joint, 0] = np.interp(new_t, old_t, xy[:, joint, 0])
        out_xy[:, joint, 1] = np.interp(new_t, old_t, xy[:, joint, 1])
        out_confidence[:, joint] = np.interp(new_t, old_t, confidence[:, joint])

    return SampledSequence(
        xy=out_xy,
        confidence=out_confidence,
        selected_indices=np.rint(new_t).astype(np.int32),
        timeline_positions=new_t,
        interpolated=True,
    )


def _normalize_01(values: np.ndarray) -> np.ndarray:
    minimum = float(values.min())
    value_range = float(values.max()) - minimum
    if value_range < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - minimum) / value_range).astype(np.float32)
