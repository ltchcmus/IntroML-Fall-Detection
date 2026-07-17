from functools import lru_cache

from fall_detection_ai.core.config import settings
from fall_detection_ai.infrastructure.pose_estimator import UltralyticsPoseEstimator
from fall_detection_ai.services.model_service import ModelService
from fall_detection_ai.services.pipeline_service import FallDetectionPipeline
from fall_detection_ai.services.pose_tracking_service import PoseTrackingService
from fall_detection_ai.services.segment_pipeline_service import SegmentPipeline
from fall_detection_ai.services.stream_state_service import StreamStateRegistry
from fall_detection_ai.tracking.bytetrack_adapter import (
    TrackerFactory,
    create_bytetrack_factory,
)
from fall_detection_ai.tracking.multi_person_tracker import TrackerConfig


@lru_cache
def get_pose_estimator() -> UltralyticsPoseEstimator:
    return UltralyticsPoseEstimator(
        settings.pose_model_path,
        model_asset=settings.pose_model_asset,
        auto_download=settings.pose_model_auto_download,
        device=settings.inference_device,
        input_size=settings.pose_input_size,
        confidence_threshold=settings.pose_confidence_threshold,
        iou_threshold=settings.pose_iou_threshold,
        bytetrack_confidence_threshold=settings.bytetrack_confidence_threshold,
    )


@lru_cache
def get_bytetrack_factory() -> TrackerFactory:
    return create_bytetrack_factory(settings.bytetrack_config)


@lru_cache
def get_classifier() -> ModelService:
    return ModelService(
        model_path=settings.model_path,
        scaler_path=settings.scaler_path,
        feature_names_path=settings.feature_names_path,
        architecture=settings.model_architecture,
        device=settings.inference_device,
    )


@lru_cache
def get_pipeline_service() -> FallDetectionPipeline:
    pose_estimator = get_pose_estimator()
    tracking_service = PoseTrackingService(
        pose_estimator,
        TrackerConfig(
            max_missing_frames=settings.tracker_max_missing_frames,
            min_iou=settings.tracker_min_iou,
            max_center_distance=settings.tracker_max_center_distance,
            iou_weight=settings.tracker_iou_weight,
            center_weight=settings.tracker_center_weight,
            pose_weight=settings.tracker_pose_weight,
        ),
        target_fps=settings.processing_fps,
        tracking_backend=settings.tracking_backend,
        bytetrack_config=settings.bytetrack_config,
        bytetrack_factory=get_bytetrack_factory(),
    )
    return FallDetectionPipeline(tracking_service, get_classifier(), settings)


@lru_cache
def get_stream_state_registry() -> StreamStateRegistry:
    return StreamStateRegistry(
        get_bytetrack_factory(),
        state_ttl_seconds=settings.stream_state_ttl_seconds,
        gap_reset_seconds=settings.stream_gap_reset_seconds,
        timestamp_tolerance_seconds=settings.stream_timestamp_tolerance_seconds,
        max_active_states=settings.stream_max_active_states,
    )


@lru_cache
def get_segment_pipeline() -> SegmentPipeline:
    return SegmentPipeline(
        get_pose_estimator(),
        get_stream_state_registry(),
        get_pipeline_service(),
        settings,
    )
