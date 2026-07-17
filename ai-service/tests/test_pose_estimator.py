from pathlib import Path

import pytest
import ultralytics
from ultralytics.utils import downloads

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.infrastructure.pose_estimator import UltralyticsPoseEstimator


def _estimator(model_path: Path, *, auto_download: bool) -> UltralyticsPoseEstimator:
    return UltralyticsPoseEstimator(
        model_path,
        model_asset="yolov8n-pose.pt",
        auto_download=auto_download,
        device="cpu",
        input_size=640,
        confidence_threshold=0.3,
        iou_threshold=0.5,
        bytetrack_confidence_threshold=0.1,
    )


def test_missing_pose_model_is_downloaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "models" / "yolov8n-pose.pt"
    calls = 0

    def fake_download(file: str | Path, **_kwargs: object) -> str:
        nonlocal calls
        calls += 1
        path = Path(file)
        path.write_bytes(b"test-weights")
        return str(path)

    monkeypatch.setattr(downloads, "attempt_download_asset", fake_download)
    estimator = _estimator(model_path, auto_download=True)

    estimator._ensure_model_file()
    estimator._ensure_model_file()

    assert model_path.read_bytes() == b"test-weights"
    assert calls == 1


def test_auto_download_can_be_disabled(tmp_path: Path) -> None:
    estimator = _estimator(tmp_path / "missing.pt", auto_download=False)

    with pytest.raises(AppError) as error:
        estimator._ensure_model_file()

    assert error.value.code == "POSE_MODEL_NOT_READY"


def test_predict_and_tracking_detections_reuse_one_yolo_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "yolov8n-pose.pt"
    model_path.write_bytes(b"test-weights")
    created: list[object] = []

    class FakeYOLO:
        def __init__(self, _path: str) -> None:
            created.append(self)

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    estimator = _estimator(model_path, auto_download=False)

    predict_model = estimator._get_model()

    assert predict_model is estimator._get_model()
    assert len(created) == 1
