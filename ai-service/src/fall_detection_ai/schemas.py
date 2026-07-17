from typing import Literal

from pydantic import BaseModel, Field

Sensitivity = Literal["low", "medium", "high"]
TrackingBackend = Literal["custom", "bytetrack"]
PoseRuntime = Literal["pytorch", "openvino"]
PredictionLabel = Literal["non_fall", "fall"]
StreamResetReason = Literal["new_stream", "stream_changed", "gap_exceeded"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    classifier_loaded: bool
    pose_model_available: bool
    scaler_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    architecture: str
    model_file: str
    pose_model_file: str
    scaler_file: str
    feature_names_file: str
    classifier_loaded: bool
    scaler_loaded: bool
    pose_model_available: bool
    dynamic_feature_dim: int | None
    checkpoint_best_epoch: int | None
    checkpoint_validation_score: float | None
    classes: list[PredictionLabel]
    skeleton_shape: list[int]
    processing_fps: float
    pose_input_size: int
    sampling_strategy: str
    default_tracking_backend: TrackingBackend
    supported_tracking_backends: list[TrackingBackend]
    default_sensitivity: Sensitivity
    supported_sensitivity: list[Sensitivity]


class PersonPrediction(BaseModel):
    track_id: int
    first_seen_seconds: float = Field(ge=0.0)
    last_seen_seconds: float = Field(ge=0.0)
    observed_frames: int = Field(ge=0)
    selected_frame_indices: list[int]
    prediction: PredictionLabel
    fall_probability: float = Field(ge=0.0, le=1.0)
    fall_detected: bool
    preprocessing_ms: float = Field(ge=0.0)
    model_inference_ms: float = Field(ge=0.0)


class PipelineTiming(BaseModel):
    upload_read_ms: float = Field(ge=0.0)
    video_decode_ms: float = Field(ge=0.0)
    pose_tracking_ms: float = Field(ge=0.0)
    track_aggregation_ms: float = Field(ge=0.0)
    preprocessing_ms: float = Field(ge=0.0)
    model_inference_ms: float = Field(ge=0.0)
    pipeline_ms: float = Field(ge=0.0)
    api_total_ms: float = Field(ge=0.0)


class VideoMetadata(BaseModel):
    filename: str | None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_fps: float = Field(gt=0.0)
    processing_fps: float = Field(gt=0.0)
    duration_seconds: float = Field(ge=0.0)
    processed_frames: int = Field(ge=0)


class VideoPredictionResponse(BaseModel):
    request_id: str
    tracking_backend: TrackingBackend
    sensitivity_used: Sensitivity
    threshold_used: float = Field(ge=0.0, le=1.0)
    fall_detected: bool
    tracks_detected: int = Field(ge=0)
    people_analyzed: int = Field(ge=0)
    metadata: VideoMetadata
    people: list[PersonPrediction]
    timing: PipelineTiming


class SegmentMetadata(BaseModel):
    filename: str | None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_fps: float = Field(gt=0.0)
    processing_fps: float = Field(gt=0.0)
    duration_seconds: float = Field(ge=0.0)
    decoded_frames: int = Field(ge=0)
    processed_frames: int = Field(ge=0)


class SegmentPredictionResponse(BaseModel):
    request_id: str
    camera_id: str
    stream_id: str
    sequence_number: int = Field(ge=0)
    segment_start_seconds: float = Field(ge=0.0)
    segment_end_seconds: float = Field(gt=0.0)
    state_reset: bool
    reset_reason: StreamResetReason | None
    sensitivity_used: Sensitivity
    threshold_used: float = Field(ge=0.0, le=1.0)
    fall_detected: bool
    tracks_active: int = Field(ge=0)
    people_analyzed: int = Field(ge=0)
    metadata: SegmentMetadata
    people: list[PersonPrediction]
    timing: PipelineTiming
