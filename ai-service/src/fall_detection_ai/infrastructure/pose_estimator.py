from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import PoseDetection


class UltralyticsPoseEstimator:
    def __init__(
        self,
        model_path: Path,
        *,
        model_asset: str,
        auto_download: bool,
        device: str,
        input_size: int,
        confidence_threshold: float,
        iou_threshold: float,
        bytetrack_confidence_threshold: float,
    ) -> None:
        self.model_path = model_path
        self.model_asset = model_asset
        self.auto_download = auto_download
        self.device = device
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.bytetrack_confidence_threshold = bytetrack_confidence_threshold
        self._model: Any | None = None
        self._lock = Lock()

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def predict(self, frame: np.ndarray) -> list[PoseDetection]:
        return self._predict(frame, self.confidence_threshold)

    def predict_for_tracking(self, frame: np.ndarray) -> list[PoseDetection]:
        return self._predict(frame, self.bytetrack_confidence_threshold)

    def _predict(self, frame: np.ndarray, confidence_threshold: float) -> list[PoseDetection]:
        with self._lock:
            model = self._get_model()
            results = model.predict(
                source=frame,
                conf=confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.input_size,
                device=self.device,
                verbose=False,
            )
        return self._extract_detections(results, frame)

    @staticmethod
    def _extract_detections(results: list[Any], frame: np.ndarray) -> list[PoseDetection]:
        if not results:
            return []
        result = results[0]
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            return []

        height, width = frame.shape[:2]
        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        box_confidence = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
        keypoints = result.keypoints.xy.detach().cpu().numpy().astype(np.float32)
        if result.keypoints.conf is None:
            keypoint_confidence = np.ones(keypoints.shape[:2], dtype=np.float32)
        else:
            keypoint_confidence = result.keypoints.conf.detach().cpu().numpy().astype(np.float32)

        scale_box = np.array([width, height, width, height], dtype=np.float32)
        scale_keypoints = np.array([width, height], dtype=np.float32)
        return [
            PoseDetection(
                bbox_xyxy=np.clip(box / scale_box, 0.0, 1.0),
                keypoints_xy=np.clip(points / scale_keypoints, 0.0, 1.0),
                keypoint_confidence=point_confidence,
                confidence=float(confidence),
            )
            for box, confidence, points, point_confidence in zip(
                boxes, box_confidence, keypoints, keypoint_confidence, strict=True
            )
        ]

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        self._ensure_model_file()
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            return self._model
        except Exception as exc:  # pragma: no cover - external model runtime
            raise AppError("POSE_MODEL_LOAD_FAILED", f"Cannot load pose model: {exc}", 503) from exc

    def _ensure_model_file(self) -> None:
        if self.model_path.is_file():
            return
        if not self.auto_download:
            raise AppError(
                "POSE_MODEL_NOT_READY",
                f"Pose model artifact was not found at {self.model_path}.",
                status_code=503,
            )

        try:
            from ultralytics.utils.downloads import attempt_download_asset

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            asset_target = self.model_path.parent / self.model_asset
            downloaded_path = Path(
                attempt_download_asset(
                    asset_target,
                    repo="ultralytics/assets",
                )
            )
            if downloaded_path.resolve() != self.model_path.resolve():
                downloaded_path.replace(self.model_path)
        except Exception as exc:  # pragma: no cover - requires external network
            raise AppError(
                "POSE_MODEL_DOWNLOAD_FAILED",
                f"Cannot download {self.model_asset} from Ultralytics: {exc}",
                status_code=503,
            ) from exc

        if not self.model_path.is_file():
            raise AppError(
                "POSE_MODEL_DOWNLOAD_FAILED",
                f"Ultralytics did not create the expected file at {self.model_path}.",
                status_code=503,
            )
