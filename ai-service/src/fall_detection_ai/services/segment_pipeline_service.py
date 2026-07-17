from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Protocol
from uuid import uuid4

import cv2
import numpy as np

from fall_detection_ai.core.config import Settings
from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import PoseDetection, SkeletonObservation
from fall_detection_ai.schemas import (
    PipelineTiming,
    SegmentMetadata,
    SegmentPredictionResponse,
    Sensitivity,
)
from fall_detection_ai.services.pipeline_service import FallDetectionPipeline
from fall_detection_ai.services.stream_state_service import (
    RollingSkeletonTrack,
    StreamLease,
    StreamState,
    StreamStateRegistry,
)


class TrackingPoseEstimator(Protocol):
    def predict_for_tracking(self, frame: np.ndarray) -> list[PoseDetection]: ...


class SegmentPipeline:
    def __init__(
        self,
        pose_estimator: TrackingPoseEstimator,
        state_registry: StreamStateRegistry,
        prediction_pipeline: FallDetectionPipeline,
        settings: Settings,
        *,
        num_keypoints: int = 17,
    ) -> None:
        self.pose_estimator = pose_estimator
        self.state_registry = state_registry
        self.prediction_pipeline = prediction_pipeline
        self.settings = settings
        self.num_keypoints = num_keypoints

    def predict_segment(
        self,
        video_bytes: bytes,
        *,
        filename: str | None,
        camera_id: str,
        stream_id: str,
        sequence_number: int,
        segment_start_seconds: float,
        segment_end_seconds: float,
        sensitivity: Sensitivity,
    ) -> SegmentPredictionResponse:
        pipeline_started = perf_counter()
        self._validate_request(video_bytes, segment_start_seconds, segment_end_seconds)
        lease = self.state_registry.acquire(
            camera_id=camera_id,
            stream_id=stream_id,
            sequence_number=sequence_number,
            segment_start_seconds=segment_start_seconds,
        )

        temporary_path: Path | None = None
        try:
            suffix = _safe_video_suffix(filename)
            with NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_file.write(video_bytes)
                temporary_file.flush()
                temporary_path = Path(temporary_file.name)
            result = self._process_segment(
                str(temporary_path),
                lease=lease,
                filename=filename,
                sequence_number=sequence_number,
                segment_start_seconds=segment_start_seconds,
                segment_end_seconds=segment_end_seconds,
                sensitivity=sensitivity,
                pipeline_started=pipeline_started,
            )
            self.state_registry.commit(
                lease,
                sequence_number=sequence_number,
                segment_end_seconds=segment_end_seconds,
            )
            return result
        except Exception:
            # Tracker state cannot be rolled back after partial frame processing.
            self.state_registry.abort(lease)
            raise
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _process_segment(
        self,
        video_path: str,
        *,
        lease: StreamLease,
        filename: str | None,
        sequence_number: int,
        segment_start_seconds: float,
        segment_end_seconds: float,
        sensitivity: Sensitivity,
        pipeline_started: float,
    ) -> SegmentPredictionResponse:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise AppError("INVALID_VIDEO", "Cannot read input video.")

        state = lease.state
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = self._source_fps(capture, segment_start_seconds, segment_end_seconds)
        decoded_frames = 0
        processed_frames = 0
        decode_seconds = 0.0
        pose_tracking_seconds = 0.0
        aggregation_seconds = 0.0
        seen_track_ids: set[int] = set()

        self._advance_timeline_gap(state, segment_start_seconds)
        if state.next_sample_timestamp is None:
            state.next_sample_timestamp = segment_start_seconds

        try:
            while True:
                decode_started = perf_counter()
                ok, frame = capture.read()
                decode_seconds += perf_counter() - decode_started
                if not ok:
                    break
                decoded_frames += 1
                if decoded_frames > self.settings.segment_max_frames:
                    raise AppError(
                        "SEGMENT_TOO_MANY_FRAMES",
                        f"Segment exceeds {self.settings.segment_max_frames} decoded frames.",
                        413,
                    )

                frame_index = state.next_frame_index
                state.next_frame_index += 1
                timestamp = segment_start_seconds + (decoded_frames - 1) / source_fps
                if (
                    timestamp
                    > segment_end_seconds + self.settings.stream_timestamp_tolerance_seconds
                ):
                    raise AppError(
                        "INVALID_SEGMENT_TIMELINE",
                        "Decoded frame timestamps exceed segment_end_seconds.",
                    )
                if timestamp + 1e-9 < state.next_sample_timestamp:
                    continue
                while state.next_sample_timestamp <= timestamp + 1e-9:
                    state.next_sample_timestamp += 1.0 / self.settings.processing_fps

                pose_started = perf_counter()
                detections = self.pose_estimator.predict_for_tracking(frame)
                assigned = state.tracker.update(detections, frame)
                pose_tracking_seconds += perf_counter() - pose_started

                aggregation_started = perf_counter()
                seen_track_ids.update(track_id for track_id, _ in assigned)
                self._append_frame(state, assigned, frame_index, timestamp)
                aggregation_seconds += perf_counter() - aggregation_started
                processed_frames += 1
        finally:
            capture.release()

        if decoded_frames == 0:
            raise AppError("INVALID_VIDEO", "Input segment contains no readable frames.")

        threshold = self.settings.sensitivity_thresholds[sensitivity]
        people = []
        for track_id in sorted(seen_track_ids):
            rolling_track = state.tracks.get(track_id)
            track = rolling_track.to_pose_track() if rolling_track is not None else None
            if track is not None:
                prediction = self.prediction_pipeline.predict_track(track, threshold)
                if prediction is not None:
                    people.append(prediction)

        preprocessing_ms = sum(person.preprocessing_ms for person in people)
        model_inference_ms = sum(person.model_inference_ms for person in people)
        pipeline_ms = (perf_counter() - pipeline_started) * 1000.0
        effective_fps = min(source_fps, self.settings.processing_fps)
        return SegmentPredictionResponse(
            request_id=str(uuid4()),
            camera_id=state.camera_id,
            stream_id=state.stream_id,
            sequence_number=sequence_number,
            segment_start_seconds=segment_start_seconds,
            segment_end_seconds=segment_end_seconds,
            state_reset=lease.reset_reason is not None,
            reset_reason=lease.reset_reason,
            sensitivity_used=sensitivity,
            threshold_used=threshold,
            fall_detected=any(person.fall_detected for person in people),
            tracks_active=len(seen_track_ids),
            people_analyzed=len(people),
            metadata=SegmentMetadata(
                filename=filename,
                width=width,
                height=height,
                source_fps=source_fps,
                processing_fps=effective_fps,
                duration_seconds=segment_end_seconds - segment_start_seconds,
                decoded_frames=decoded_frames,
                processed_frames=processed_frames,
            ),
            people=people,
            timing=PipelineTiming(
                upload_read_ms=0.0,
                video_decode_ms=decode_seconds * 1000.0,
                pose_tracking_ms=pose_tracking_seconds * 1000.0,
                track_aggregation_ms=aggregation_seconds * 1000.0,
                preprocessing_ms=preprocessing_ms,
                model_inference_ms=model_inference_ms,
                pipeline_ms=pipeline_ms,
                api_total_ms=pipeline_ms,
            ),
        )

    def _append_frame(
        self,
        state: StreamState,
        assigned: list[tuple[int, PoseDetection]],
        frame_index: int,
        timestamp: float,
    ) -> None:
        assigned_map = {track_id: detection for track_id, detection in assigned}
        for track_id, track in list(state.tracks.items()):
            detection = assigned_map.pop(track_id, None)
            track.append(self._observation(frame_index, timestamp, detection))

        for track_id, detection in assigned_map.items():
            self._ensure_track_capacity(state)
            track = state.tracks.setdefault(track_id, RollingSkeletonTrack(track_id))
            track.append(self._observation(frame_index, timestamp, detection))

        cutoff = timestamp - self.settings.stream_rolling_window_seconds
        for track_id, track in list(state.tracks.items()):
            track.prune(cutoff, self.settings.stream_max_frames_per_track)
            if (
                timestamp - track.last_observed_seconds
                > self.settings.stream_track_retention_seconds
            ):
                del state.tracks[track_id]

    def _observation(
        self,
        frame_index: int,
        timestamp: float,
        detection: PoseDetection | None,
    ) -> SkeletonObservation:
        if detection is None:
            return SkeletonObservation(
                frame_index=frame_index,
                timestamp_seconds=timestamp,
                bbox_xyxy=np.zeros(4, dtype=np.float32),
                xy=np.zeros((self.num_keypoints, 2), dtype=np.float32),
                confidence=np.zeros(self.num_keypoints, dtype=np.float32),
                observed=False,
            )
        return SkeletonObservation(
            frame_index=frame_index,
            timestamp_seconds=timestamp,
            bbox_xyxy=detection.bbox_xyxy.astype(np.float32),
            xy=detection.keypoints_xy.astype(np.float32),
            confidence=detection.keypoint_confidence.astype(np.float32),
            observed=True,
        )

    def _ensure_track_capacity(self, state: StreamState) -> None:
        if len(state.tracks) < self.settings.stream_max_tracks:
            return
        oldest_id = min(
            state.tracks,
            key=lambda track_id: state.tracks[track_id].last_observed_seconds,
        )
        del state.tracks[oldest_id]

    def _advance_timeline_gap(self, state: StreamState, segment_start_seconds: float) -> None:
        if state.next_sample_timestamp is None:
            return
        missing_frames = 0
        while state.next_sample_timestamp < segment_start_seconds - 1e-9:
            state.next_sample_timestamp += 1.0 / self.settings.processing_fps
            missing_frames += 1
        state.tracker.advance_empty(missing_frames)

    def _source_fps(
        self,
        capture: cv2.VideoCapture,
        segment_start_seconds: float,
        segment_end_seconds: float,
    ) -> float:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source_fps > 0.0:
            return source_fps
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = segment_end_seconds - segment_start_seconds
        return frame_count / duration if frame_count > 0 else self.settings.processing_fps

    @staticmethod
    def _validate_request(video_bytes: bytes, start_seconds: float, end_seconds: float) -> None:
        if not video_bytes:
            raise AppError("INVALID_VIDEO", "Input segment is empty.")
        if not np.isfinite(start_seconds) or not np.isfinite(end_seconds):
            raise AppError("INVALID_SEGMENT_TIMELINE", "Segment timestamps must be finite.")
        if start_seconds < 0.0 or end_seconds <= start_seconds:
            raise AppError(
                "INVALID_SEGMENT_TIMELINE",
                "segment_end_seconds must be greater than segment_start_seconds.",
            )


def _safe_video_suffix(filename: str | None) -> str:
    suffix = Path(filename or "segment.mp4").suffix.lower()
    return suffix if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm"} else ".mp4"
