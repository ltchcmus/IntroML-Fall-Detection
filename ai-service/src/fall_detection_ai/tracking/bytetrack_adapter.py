from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from fall_detection_ai.domain.models import PoseDetection


class PersonTracker(Protocol):
    def update(
        self, detections: list[PoseDetection], frame: np.ndarray
    ) -> list[tuple[int, PoseDetection]]: ...

    def advance_empty(self, frames: int) -> None: ...

    def reset(self) -> None: ...


TrackerFactory = Callable[[], PersonTracker]


class ByteTrackAdapter:
    """Feed pose-model boxes into one isolated Ultralytics BYTETracker."""

    def __init__(self, tracker_config: str | Path = "bytetrack.yaml") -> None:
        self._tracker = _build_isolated_tracker(_load_tracker_args(tracker_config))

    def update(
        self, detections: list[PoseDetection], frame: np.ndarray
    ) -> list[tuple[int, PoseDetection]]:
        from ultralytics.engine.results import Boxes

        height, width = frame.shape[:2]
        boxes = np.zeros((len(detections), 6), dtype=np.float32)
        if detections:
            scale = np.array([width, height, width, height], dtype=np.float32)
            boxes[:, :4] = np.stack([item.bbox_xyxy for item in detections]) * scale
            boxes[:, 4] = [item.confidence for item in detections]
            boxes[:, 5] = 0.0  # YOLO Pose has one person class.

        tracked = self._tracker.update(Boxes(boxes, (height, width)), frame)
        assigned: list[tuple[int, PoseDetection]] = []
        for row in tracked:
            detection_index = int(row[-1])
            if 0 <= detection_index < len(detections):
                assigned.append((int(row[4]), detections[detection_index]))
        return sorted(assigned, key=lambda item: item[0])

    def advance_empty(self, frames: int) -> None:
        if frames <= 0:
            return
        from ultralytics.engine.results import Boxes

        empty = Boxes(np.empty((0, 6), dtype=np.float32), (1, 1))
        for _ in range(frames):
            self._tracker.update(empty, None)

    def reset(self) -> None:
        self._tracker.reset()


def create_bytetrack_factory(tracker_config: str | Path) -> TrackerFactory:
    return lambda: ByteTrackAdapter(tracker_config)


def _load_tracker_args(tracker_config: str | Path) -> Namespace:
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    config_path = check_yaml(str(tracker_config))
    values = YAML.load(config_path)
    if values.get("tracker_type") != "bytetrack":
        raise ValueError(f"Expected a ByteTrack config, received {config_path}.")
    return Namespace(**values)


def _build_isolated_tracker(args: Namespace) -> Any:
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack

    class StreamTrack(STrack):
        _stream_count = 0

        @staticmethod
        def next_id() -> int:
            StreamTrack._stream_count += 1
            return StreamTrack._stream_count

        @staticmethod
        def reset_id() -> None:
            StreamTrack._stream_count = 0

    class StreamByteTracker(BYTETracker):
        track_class = StreamTrack

        @staticmethod
        def reset_id() -> None:
            StreamTrack.reset_id()

    return StreamByteTracker(args)
