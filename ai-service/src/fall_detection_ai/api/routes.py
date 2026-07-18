from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from fall_detection_ai.api.dependencies import get_pipeline_service, get_segment_pipeline
from fall_detection_ai.core.config import settings
from fall_detection_ai.core.errors import AppError
from fall_detection_ai.schemas import (
    HealthResponse,
    ModelInfoResponse,
    Sensitivity,
    SegmentPredictionResponse,
    TrackingBackend,
    VideoPredictionResponse,
)
from fall_detection_ai.services.pipeline_service import FallDetectionPipeline
from fall_detection_ai.services.segment_pipeline_service import SegmentPipeline

router = APIRouter()
PipelineDependency = Annotated[FallDetectionPipeline, Depends(get_pipeline_service)]
SegmentPipelineDependency = Annotated[SegmentPipeline, Depends(get_segment_pipeline)]


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(pipeline: PipelineDependency) -> HealthResponse:
    classifier_loaded = pipeline.classifier.model_loaded
    scaler_loaded = pipeline.classifier.scaler_loaded
    pose_model_available = pipeline.tracking_service.pose_model_available
    return HealthResponse(
        status=(
            "ok" if classifier_loaded and scaler_loaded and pose_model_available else "degraded"
        ),
        classifier_loaded=classifier_loaded,
        pose_model_available=pose_model_available,
        scaler_loaded=scaler_loaded,
    )


@router.get("/api/v1/model", response_model=ModelInfoResponse, tags=["model"])
def model_info(pipeline: PipelineDependency) -> ModelInfoResponse:
    metadata = pipeline.classifier.checkpoint_metadata
    validation_score = metadata.get("best_val_f1_fall", metadata.get("best_val_f1"))
    if validation_score is None:
        validation_score = metadata.get("val_metrics", {}).get("f1_fall")
    return ModelInfoResponse(
        model_name="Fall Detection Model",
        model_version=settings.model_path.parent.name,
        architecture=settings.model_architecture,
        model_file=settings.model_path.name,
        pose_model_file=settings.pose_model_path.name,
        scaler_file=(
            getattr(pipeline.classifier, "scaler_source", None) or settings.scaler_path.name
        ),
        feature_names_file=(
            settings.feature_names_path.name
            if getattr(pipeline.classifier, "feature_names", None) is not None
            else "generated:architecture_default"
        ),
        classifier_loaded=pipeline.classifier.model_loaded,
        scaler_loaded=pipeline.classifier.scaler_loaded,
        pose_model_available=pipeline.tracking_service.pose_model_available,
        dynamic_feature_dim=pipeline.classifier.expected_feature_dim,
        checkpoint_best_epoch=metadata.get("best_epoch"),
        checkpoint_validation_score=validation_score,
        classes=["non_fall", "fall"],
        skeleton_shape=[settings.target_frames, 17, 3],
        processing_fps=settings.processing_fps,
        pose_input_size=settings.pose_input_size,
        sampling_strategy=settings.sampling_strategy,
        default_tracking_backend=settings.tracking_backend,
        supported_tracking_backends=["custom", "bytetrack"],
        default_sensitivity=settings.default_sensitivity,
        supported_sensitivity=["low", "medium", "high"],
    )


@router.post(
    "/api/v1/predictions/video",
    response_model=VideoPredictionResponse,
    tags=["predictions"],
)
async def predict_video(
    pipeline: PipelineDependency,
    file: Annotated[UploadFile, File(description="Video containing one or more people")],
    sensitivity: Annotated[Sensitivity, Form()] = settings.default_sensitivity,
    tracker_backend: Annotated[TrackingBackend | None, Form()] = None,
) -> VideoPredictionResponse:
    api_started = perf_counter()
    upload_started = perf_counter()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    video_bytes = await file.read(max_bytes + 1)
    upload_read_ms = (perf_counter() - upload_started) * 1000.0
    if len(video_bytes) > max_bytes:
        raise AppError(
            "VIDEO_TOO_LARGE",
            f"Video exceeds the {settings.max_upload_size_mb} MB upload limit.",
            status_code=413,
        )
    response = await run_in_threadpool(
        pipeline.predict_video,
        video_bytes,
        filename=file.filename,
        sensitivity=sensitivity,
        tracking_backend=tracker_backend,
    )
    response.timing.upload_read_ms = upload_read_ms
    measured_total_ms = (perf_counter() - api_started) * 1000.0
    response.timing.api_total_ms = max(
        measured_total_ms,
        response.timing.pipeline_ms + upload_read_ms,
    )
    return response


@router.post(
    "/api/v1/predictions/segment",
    response_model=SegmentPredictionResponse,
    tags=["predictions"],
)
async def predict_segment(
    pipeline: SegmentPipelineDependency,
    file: Annotated[UploadFile, File(description="A new, non-overlapping video segment")],
    camera_id: Annotated[str, Form(min_length=1, max_length=128)],
    stream_id: Annotated[str, Form(min_length=1, max_length=128)],
    sequence_number: Annotated[int, Form(ge=0)],
    segment_start_seconds: Annotated[float, Form(ge=0.0)],
    segment_end_seconds: Annotated[float, Form(gt=0.0)],
    sensitivity: Annotated[Sensitivity, Form()] = settings.default_sensitivity,
) -> SegmentPredictionResponse:
    api_started = perf_counter()
    upload_started = perf_counter()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    video_bytes = await file.read(max_bytes + 1)
    upload_read_ms = (perf_counter() - upload_started) * 1000.0
    if len(video_bytes) > max_bytes:
        raise AppError(
            "VIDEO_TOO_LARGE",
            f"Video exceeds the {settings.max_upload_size_mb} MB upload limit.",
            status_code=413,
        )

    response = await run_in_threadpool(
        pipeline.predict_segment,
        video_bytes,
        filename=file.filename,
        camera_id=camera_id,
        stream_id=stream_id,
        sequence_number=sequence_number,
        segment_start_seconds=segment_start_seconds,
        segment_end_seconds=segment_end_seconds,
        sensitivity=sensitivity,
    )
    response.timing.upload_read_ms = upload_read_ms
    measured_total_ms = (perf_counter() - api_started) * 1000.0
    response.timing.api_total_ms = max(
        measured_total_ms,
        response.timing.pipeline_ms + upload_read_ms,
    )
    return response
