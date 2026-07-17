from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseDetection:
    bbox_xyxy: np.ndarray
    keypoints_xy: np.ndarray
    keypoint_confidence: np.ndarray
    confidence: float


@dataclass(frozen=True)
class TrackedPose:
    track_id: int
    source_frame_index: int
    timestamp_seconds: float
    bbox_xyxy: np.ndarray
    xy: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class SkeletonObservation:
    frame_index: int
    timestamp_seconds: float
    bbox_xyxy: np.ndarray
    xy: np.ndarray
    confidence: np.ndarray
    observed: bool


@dataclass
class PoseTrack:
    track_id: int
    source_frame_indices: np.ndarray
    timestamps_seconds: np.ndarray
    xy: np.ndarray
    confidence: np.ndarray
    observed: np.ndarray

    @property
    def observed_frames(self) -> int:
        return int(self.observed.sum())


@dataclass(frozen=True)
class VideoMetadataData:
    width: int
    height: int
    source_fps: float
    processing_fps: float
    duration_seconds: float
    processed_frames: int


@dataclass
class TrackingResult:
    metadata: VideoMetadataData
    tracks: list[PoseTrack]
    timing: "TrackingTimingData"


@dataclass(frozen=True)
class TrackingTimingData:
    video_decode_ms: float
    pose_tracking_ms: float
    track_aggregation_ms: float
    total_ms: float


@dataclass(frozen=True)
class SampledSequence:
    xy: np.ndarray
    confidence: np.ndarray
    selected_indices: np.ndarray
    timeline_positions: np.ndarray
    interpolated: bool
