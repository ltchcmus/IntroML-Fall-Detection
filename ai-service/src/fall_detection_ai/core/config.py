from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from fall_detection_ai.schemas import PoseRuntime, Sensitivity, TrackingBackend


class Settings(BaseSettings):
    app_name: str = "Fall Detection AI Service"
    app_env: str = "local"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    model_path: Path = Path("models/bigru_v1/best_model.pth")
    model_architecture: Literal["bigru", "tcn", "stgcn"] = "tcn"
    scaler_path: Path = Path("models/bigru_v1/feature_scaler.pkl")
    feature_names_path: Path = Path("models/bigru_v1/feature_names.json")
    pose_model_path: Path = Path("models/yolov8n-pose.pt")
    pose_model_asset: str = "yolov8n-pose.pt"
    pose_model_auto_download: bool = True
    pose_runtime: PoseRuntime = "openvino"
    pose_openvino_model_path: Path = Path("models/yolov8n-pose_openvino_model")
    pose_openvino_auto_export: bool = True
    pose_openvino_device: str = "CPU"
    inference_device: str = "cpu"

    pose_input_size: int = Field(default=640, ge=32)
    pose_confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    pose_iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    keypoint_confidence_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    processing_fps: float = Field(default=15.0, gt=0.0)

    tracking_backend: TrackingBackend = "bytetrack"
    bytetrack_config: str = "bytetrack.yaml"
    bytetrack_confidence_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    tracker_max_missing_frames: int = Field(default=15, ge=0)
    tracker_min_iou: float = Field(default=0.05, ge=0.0, le=1.0)
    tracker_max_center_distance: float = Field(default=0.35, gt=0.0)
    tracker_iou_weight: float = Field(default=0.55, ge=0.0)
    tracker_center_weight: float = Field(default=0.30, ge=0.0)
    tracker_pose_weight: float = Field(default=0.15, ge=0.0)

    target_frames: int = Field(default=32, gt=0)
    sampling_strategy: Literal["hybrid", "uniform"] = "hybrid"
    sampling_motion_weight: float = Field(default=0.55, ge=0.0)
    sampling_quality_weight: float = Field(default=0.45, ge=0.0)
    smoothing_window: int = Field(default=5, gt=0)
    use_fps_for_derivatives: bool = False

    pose_quality_gate_enabled: bool = True
    pose_quality_min_torso_visible_ratio: float = Field(default=0.40, ge=0.0, le=1.0)
    pose_quality_min_median_visible_keypoints: int = Field(default=6, ge=1, le=17)
    fall_confirmation_enabled: bool = True
    fall_max_drop_duration_seconds: float = Field(default=2.00, gt=0.0)
    fall_min_center_drop_torso_lengths: float = Field(default=0.45, gt=0.0)
    fall_min_downward_speed_torso_lengths_per_second: float = Field(default=0.35, gt=0.0)
    fall_min_trunk_angle_change_degrees: float = Field(default=20.0, ge=0.0, le=90.0)
    fall_min_final_trunk_angle_degrees: float = Field(default=40.0, ge=0.0, le=90.0)
    fall_min_final_center_drop_torso_lengths: float = Field(default=0.25, ge=0.0)
    fall_endpoint_window_ratio: float = Field(default=0.25, gt=0.0, le=0.5)

    minimum_track_frames: int = Field(default=8, gt=0)
    max_upload_size_mb: int = Field(default=200, gt=0)

    stream_rolling_window_seconds: float = Field(default=6.0, gt=0.0)
    stream_max_frames_per_track: int = Field(default=256, gt=0)
    stream_max_tracks: int = Field(default=64, gt=0)
    stream_track_retention_seconds: float = Field(default=3.0, gt=0.0)
    stream_state_ttl_seconds: float = Field(default=120.0, gt=0.0)
    stream_cleanup_interval_seconds: float = Field(default=30.0, gt=0.0)
    stream_gap_reset_seconds: float = Field(default=3.0, gt=0.0)
    stream_timestamp_tolerance_seconds: float = Field(default=0.1, ge=0.0)
    stream_max_active_states: int = Field(default=128, gt=0)
    segment_max_frames: int = Field(default=600, gt=0)

    default_sensitivity: Sensitivity = "medium"
    sensitivity_threshold_low: float = Field(default=0.75, ge=0.0, le=1.0)
    sensitivity_threshold_medium: float = Field(default=0.50, ge=0.0, le=1.0)
    sensitivity_threshold_high: float = Field(default=0.35, ge=0.0, le=1.0)

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def sensitivity_thresholds(self) -> dict[Sensitivity, float]:
        return {
            "low": self.sensitivity_threshold_low,
            "medium": self.sensitivity_threshold_medium,
            "high": self.sensitivity_threshold_high,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
