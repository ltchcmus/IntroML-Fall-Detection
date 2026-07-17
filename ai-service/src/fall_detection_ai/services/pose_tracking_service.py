from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import (
    PoseDetection,
    PoseTrack,
    TrackedPose,
    TrackingResult,
    TrackingTimingData,
    VideoMetadataData,
)
from fall_detection_ai.schemas import TrackingBackend
from fall_detection_ai.tracking.bytetrack_adapter import (
    TrackerFactory,
    create_bytetrack_factory,
)
from fall_detection_ai.tracking.multi_person_tracker import MultiPersonTracker, TrackerConfig

FrameCallback = Callable[[np.ndarray, list[TrackedPose]], None]


class PoseEstimator(Protocol):
    @property
    def available(self) -> bool: ...

    def predict(self, frame: np.ndarray) -> list[PoseDetection]: ...

    def predict_for_tracking(self, frame: np.ndarray) -> list[PoseDetection]: ...


class FrameAssigner(Protocol):
    def __call__(self, frame: np.ndarray) -> list[tuple[int, PoseDetection]]: ...


@dataclass
class _TrackBuffer:
    track_id: int
    frame_indices: list[int] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    xy: list[np.ndarray] = field(default_factory=list)
    confidence: list[np.ndarray] = field(default_factory=list)
    observed: list[bool] = field(default_factory=list)

    def append(
        self,
        frame_index: int,
        timestamp: float,
        detection: PoseDetection | None,
        num_keypoints: int,
    ) -> None:
        self.frame_indices.append(frame_index)
        self.timestamps.append(timestamp)
        if detection is None:
            self.xy.append(np.zeros((num_keypoints, 2), dtype=np.float32))
            self.confidence.append(np.zeros(num_keypoints, dtype=np.float32))
            self.observed.append(False)
        else:
            self.xy.append(detection.keypoints_xy.astype(np.float32))
            self.confidence.append(detection.keypoint_confidence.astype(np.float32))
            self.observed.append(True)

    def build(self) -> PoseTrack | None:
        if not any(self.observed):
            return None
        last_observed = len(self.observed) - 1 - self.observed[::-1].index(True)
        end = last_observed + 1
        return PoseTrack(
            track_id=self.track_id,
            source_frame_indices=np.asarray(self.frame_indices[:end], dtype=np.int32),
            timestamps_seconds=np.asarray(self.timestamps[:end], dtype=np.float32),
            xy=np.stack(self.xy[:end]),
            confidence=np.stack(self.confidence[:end]),
            observed=np.asarray(self.observed[:end], dtype=bool),
        )


class PoseTrackingService:
    def __init__(
        self,
        pose_estimator: PoseEstimator,
        tracker_config: TrackerConfig,
        *,
        target_fps: float,
        tracking_backend: TrackingBackend,
        bytetrack_config: str,
        bytetrack_factory: TrackerFactory | None = None,
        num_keypoints: int = 17,
    ) -> None:
        self.pose_estimator = pose_estimator
        self.tracker_config = tracker_config
        self.target_fps = target_fps
        self.tracking_backend = tracking_backend
        self.bytetrack_config = bytetrack_config
        self.bytetrack_factory = bytetrack_factory or create_bytetrack_factory(bytetrack_config)
        self.num_keypoints = num_keypoints

    @property
    def pose_model_available(self) -> bool:
        return self.pose_estimator.available

    def track_video(
        self,
        video_path: str | Path,
        on_frame: FrameCallback | None = None,
        backend: TrackingBackend | None = None,
    ) -> TrackingResult:
        total_started = perf_counter()
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise AppError("INVALID_VIDEO", "Cannot read input video.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source_fps <= 0.0:
            source_fps = self.target_fps
        total_source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        selected_backend = backend or self.tracking_backend
        if selected_backend == "custom":
            tracker = MultiPersonTracker(self.tracker_config)

            def assign_frame(frame: np.ndarray) -> list[tuple[int, PoseDetection]]:
                return tracker.update(self.pose_estimator.predict(frame))

            return self._process_capture(
                capture,
                assign_frame,
                width=width,
                height=height,
                source_fps=source_fps,
                total_source_frames=total_source_frames,
                total_started=total_started,
                on_frame=on_frame,
            )

        tracker = self.bytetrack_factory()

        def assign_frame(frame: np.ndarray) -> list[tuple[int, PoseDetection]]:
            return tracker.update(self.pose_estimator.predict_for_tracking(frame), frame)

        return self._process_capture(
            capture,
            assign_frame,
            width=width,
            height=height,
            source_fps=source_fps,
            total_source_frames=total_source_frames,
            total_started=total_started,
            on_frame=on_frame,
        )

    def _process_capture(
        self,
        capture: cv2.VideoCapture,
        assign_frame: FrameAssigner,
        *,
        width: int,
        height: int,
        source_fps: float,
        total_source_frames: int,
        total_started: float,
        on_frame: FrameCallback | None,
    ) -> TrackingResult:
        buffers: dict[int, _TrackBuffer] = {}
        source_frame_index = 0
        processed_frames = 0
        next_sample_time = 0.0
        last_timestamp = 0.0
        video_decode_seconds = 0.0
        pose_tracking_seconds = 0.0
        aggregation_seconds = 0.0

        try:
            while True:
                decode_started = perf_counter()
                ok, frame = capture.read()
                video_decode_seconds += perf_counter() - decode_started
                if not ok:
                    break
                timestamp = source_frame_index / source_fps
                last_timestamp = timestamp
                if timestamp + 1e-9 < next_sample_time:
                    source_frame_index += 1
                    continue
                while next_sample_time <= timestamp + 1e-9:
                    next_sample_time += 1.0 / self.target_fps

                tracking_started = perf_counter()
                assigned = assign_frame(frame)
                pose_tracking_seconds += perf_counter() - tracking_started

                aggregation_started = perf_counter()
                assigned_map = {track_id: detection for track_id, detection in assigned}
                observations: list[TrackedPose] = []

                for track_id, buffer in buffers.items():
                    detection = assigned_map.pop(track_id, None)
                    buffer.append(
                        source_frame_index,
                        timestamp,
                        detection,
                        self.num_keypoints,
                    )
                    if detection is not None:
                        observations.append(
                            TrackedPose(
                                track_id=track_id,
                                source_frame_index=source_frame_index,
                                timestamp_seconds=timestamp,
                                bbox_xyxy=detection.bbox_xyxy,
                                xy=detection.keypoints_xy,
                                confidence=detection.keypoint_confidence,
                            )
                        )

                for track_id, detection in assigned_map.items():
                    buffer = buffers.setdefault(track_id, _TrackBuffer(track_id))
                    buffer.append(
                        source_frame_index,
                        timestamp,
                        detection,
                        self.num_keypoints,
                    )
                    observations.append(
                        TrackedPose(
                            track_id=track_id,
                            source_frame_index=source_frame_index,
                            timestamp_seconds=timestamp,
                            bbox_xyxy=detection.bbox_xyxy,
                            xy=detection.keypoints_xy,
                            confidence=detection.keypoint_confidence,
                        )
                    )

                if on_frame is not None:
                    on_frame(frame, observations)
                aggregation_seconds += perf_counter() - aggregation_started
                processed_frames += 1
                source_frame_index += 1
        finally:
            capture.release()

        if processed_frames == 0:
            raise AppError("INVALID_VIDEO", "Input video contains no readable frames.")

        tracks = [track for buffer in buffers.values() if (track := buffer.build())]
        duration = total_source_frames / source_fps if total_source_frames > 0 else last_timestamp
        effective_fps = min(source_fps, self.target_fps)
        return TrackingResult(
            metadata=VideoMetadataData(
                width=width,
                height=height,
                source_fps=source_fps,
                processing_fps=effective_fps,
                duration_seconds=max(duration, 0.0),
                processed_frames=processed_frames,
            ),
            tracks=sorted(tracks, key=lambda track: track.track_id),
            timing=TrackingTimingData(
                video_decode_ms=video_decode_seconds * 1000.0,
                pose_tracking_ms=pose_tracking_seconds * 1000.0,
                track_aggregation_ms=aggregation_seconds * 1000.0,
                total_ms=(perf_counter() - total_started) * 1000.0,
            ),
        )
