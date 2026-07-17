from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Protocol
from uuid import uuid4

import numpy as np

from fall_detection_ai.core.config import Settings
from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import PoseTrack
from fall_detection_ai.preprocessing.features import (
    extract_dynamic_features,
    interpolate_low_confidence,
)
from fall_detection_ai.preprocessing.normalization import body_normalize
from fall_detection_ai.preprocessing.sampling import SamplingConfig, sample_sequence
from fall_detection_ai.schemas import (
    PersonPrediction,
    PipelineTiming,
    Sensitivity,
    TrackingBackend,
    VideoMetadata,
    VideoPredictionResponse,
)
from fall_detection_ai.services.pose_tracking_service import PoseTrackingService


class Classifier(Protocol):
    @property
    def model_loaded(self) -> bool: ...

    @property
    def scaler_loaded(self) -> bool: ...

    def predict_probability(
        self, skeleton: np.ndarray, dynamic_features: dict[str, float]
    ) -> float: ...


class FallDetectionPipeline:
    def __init__(
        self,
        tracking_service: PoseTrackingService,
        classifier: Classifier,
        settings: Settings,
    ) -> None:
        self.tracking_service = tracking_service
        self.classifier = classifier
        self.settings = settings
        self.sampling_config = SamplingConfig(
            target_frames=settings.target_frames,
            strategy=settings.sampling_strategy,
            motion_weight=settings.sampling_motion_weight,
            quality_weight=settings.sampling_quality_weight,
        )

    def predict_video(
        self,
        video_bytes: bytes,
        *,
        filename: str | None,
        sensitivity: Sensitivity,
        tracking_backend: TrackingBackend | None = None,
    ) -> VideoPredictionResponse:
        pipeline_started = perf_counter()
        if not video_bytes:
            raise AppError("INVALID_VIDEO", "Input video is empty.")

        suffix = _safe_video_suffix(filename)
        with NamedTemporaryFile(suffix=suffix, delete=True) as temporary_file:
            temporary_file.write(video_bytes)
            temporary_file.flush()
            selected_backend = tracking_backend or self.settings.tracking_backend
            tracking_result = self.tracking_service.track_video(
                temporary_file.name, backend=selected_backend
            )

        threshold = self.settings.sensitivity_thresholds[sensitivity]
        people = [
            person
            for track in tracking_result.tracks
            if (person := self.predict_track(track, threshold)) is not None
        ]
        preprocessing_ms = sum(person.preprocessing_ms for person in people)
        model_inference_ms = sum(person.model_inference_ms for person in people)
        pipeline_ms = (perf_counter() - pipeline_started) * 1000.0
        return VideoPredictionResponse(
            request_id=str(uuid4()),
            tracking_backend=selected_backend,
            sensitivity_used=sensitivity,
            threshold_used=threshold,
            fall_detected=any(person.fall_detected for person in people),
            tracks_detected=len(tracking_result.tracks),
            people_analyzed=len(people),
            metadata=VideoMetadata(
                filename=filename,
                **tracking_result.metadata.__dict__,
            ),
            people=people,
            timing=PipelineTiming(
                upload_read_ms=0.0,
                video_decode_ms=tracking_result.timing.video_decode_ms,
                pose_tracking_ms=tracking_result.timing.pose_tracking_ms,
                track_aggregation_ms=tracking_result.timing.track_aggregation_ms,
                preprocessing_ms=preprocessing_ms,
                model_inference_ms=model_inference_ms,
                pipeline_ms=pipeline_ms,
                api_total_ms=pipeline_ms,
            ),
        )

    def predict_track(self, track: PoseTrack, threshold: float) -> PersonPrediction | None:
        if track.observed_frames < self.settings.minimum_track_frames:
            return None

        preprocessing_started = perf_counter()
        filled_xy = interpolate_low_confidence(
            track.xy,
            track.confidence,
            self.settings.keypoint_confidence_threshold,
        )
        sampled = sample_sequence(filled_xy, track.confidence, self.sampling_config)
        normalized_xy = body_normalize(
            sampled.xy,
            sampled.confidence,
            self.settings.keypoint_confidence_threshold,
        )
        skeleton = np.concatenate((normalized_xy, sampled.confidence[..., None]), axis=2).astype(
            np.float32
        )
        dynamic_features = extract_dynamic_features(
            track.xy,
            track.confidence,
            confidence_threshold=self.settings.keypoint_confidence_threshold,
            smoothing_window=self.settings.smoothing_window,
            fps=_effective_track_fps(track.timestamps_seconds, self.settings.processing_fps),
            use_fps_for_derivatives=self.settings.use_fps_for_derivatives,
        )
        dynamic_features["num_frames_source"] = float(len(track.xy))
        dynamic_features["use_fps_for_derivatives"] = float(self.settings.use_fps_for_derivatives)
        preprocessing_ms = (perf_counter() - preprocessing_started) * 1000.0

        inference_started = perf_counter()
        probability = float(
            np.clip(
                self.classifier.predict_probability(skeleton, dynamic_features),
                0.0,
                1.0,
            )
        )
        model_inference_ms = (perf_counter() - inference_started) * 1000.0
        fall_detected = probability >= threshold
        return PersonPrediction(
            track_id=track.track_id,
            first_seen_seconds=float(track.timestamps_seconds[0]),
            last_seen_seconds=float(track.timestamps_seconds[-1]),
            observed_frames=track.observed_frames,
            selected_frame_indices=track.source_frame_indices[sampled.selected_indices].tolist(),
            prediction="fall" if fall_detected else "non_fall",
            fall_probability=round(probability, 6),
            fall_detected=fall_detected,
            preprocessing_ms=preprocessing_ms,
            model_inference_ms=model_inference_ms,
        )


def _safe_video_suffix(filename: str | None) -> str:
    suffix = Path(filename or "upload.mp4").suffix.lower()
    return suffix if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm"} else ".mp4"


def _effective_track_fps(timestamps: np.ndarray, fallback: float) -> float:
    if timestamps.size < 2:
        return fallback
    intervals = np.diff(timestamps.astype(np.float64))
    valid = intervals[intervals > 1e-6]
    if valid.size == 0:
        return fallback
    return float(1.0 / np.median(valid))
