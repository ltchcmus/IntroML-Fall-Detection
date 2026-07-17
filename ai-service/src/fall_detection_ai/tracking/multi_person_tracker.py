from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from fall_detection_ai.domain.models import PoseDetection


@dataclass(frozen=True)
class TrackerConfig:
    max_missing_frames: int = 15
    min_iou: float = 0.05
    max_center_distance: float = 0.35
    iou_weight: float = 0.55
    center_weight: float = 0.30
    pose_weight: float = 0.15


@dataclass
class _TrackState:
    track_id: int
    bbox_xyxy: np.ndarray
    previous_bbox_xyxy: np.ndarray
    keypoints_xy: np.ndarray
    keypoint_confidence: np.ndarray
    missing_frames: int = 0

    @property
    def predicted_bbox(self) -> np.ndarray:
        return self.bbox_xyxy + (self.bbox_xyxy - self.previous_bbox_xyxy)


class MultiPersonTracker:
    """Assign stable IDs using global bbox, center and pose matching."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 1

    @property
    def active_track_ids(self) -> set[int]:
        return set(self._tracks)

    def update(self, detections: list[PoseDetection]) -> list[tuple[int, PoseDetection]]:
        if not self._tracks:
            return [self._start_track(detection) for detection in detections]

        track_ids = list(self._tracks)
        matches: list[tuple[int, int]] = []
        if detections:
            cost = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float32)
            for row, track_id in enumerate(track_ids):
                track = self._tracks[track_id]
                for column, detection in enumerate(detections):
                    pair_cost = self._association_cost(track, detection)
                    if pair_cost is not None:
                        cost[row, column] = pair_cost
            rows, columns = linear_sum_assignment(cost)
            matches = [
                (int(row), int(column))
                for row, column in zip(rows, columns, strict=True)
                if cost[row, column] < 1e5
            ]

        matched_tracks = {row for row, _ in matches}
        matched_detections = {column for _, column in matches}
        output: list[tuple[int, PoseDetection]] = []

        for row, column in matches:
            track_id = track_ids[row]
            detection = detections[column]
            self._update_track(self._tracks[track_id], detection)
            output.append((track_id, detection))

        for row, track_id in enumerate(track_ids):
            if row in matched_tracks:
                continue
            track = self._tracks[track_id]
            track.missing_frames += 1
            if track.missing_frames > self.config.max_missing_frames:
                del self._tracks[track_id]

        for column, detection in enumerate(detections):
            if column not in matched_detections:
                output.append(self._start_track(detection))
        return sorted(output, key=lambda item: item[0])

    def _start_track(self, detection: PoseDetection) -> tuple[int, PoseDetection]:
        track_id = self._next_track_id
        self._next_track_id += 1
        self._tracks[track_id] = _TrackState(
            track_id=track_id,
            bbox_xyxy=detection.bbox_xyxy.copy(),
            previous_bbox_xyxy=detection.bbox_xyxy.copy(),
            keypoints_xy=detection.keypoints_xy.copy(),
            keypoint_confidence=detection.keypoint_confidence.copy(),
        )
        return track_id, detection

    @staticmethod
    def _update_track(track: _TrackState, detection: PoseDetection) -> None:
        track.previous_bbox_xyxy = track.bbox_xyxy.copy()
        track.bbox_xyxy = detection.bbox_xyxy.copy()
        track.keypoints_xy = detection.keypoints_xy.copy()
        track.keypoint_confidence = detection.keypoint_confidence.copy()
        track.missing_frames = 0

    def _association_cost(self, track: _TrackState, detection: PoseDetection) -> float | None:
        predicted_bbox = np.clip(track.predicted_bbox, 0.0, 1.0)
        iou = _bbox_iou(predicted_bbox, detection.bbox_xyxy)
        center_distance = float(
            np.linalg.norm(_bbox_center(predicted_bbox) - _bbox_center(detection.bbox_xyxy))
        )
        if iou < self.config.min_iou and center_distance > self.config.max_center_distance:
            return None

        pose_distance = _pose_distance(
            track.keypoints_xy,
            track.keypoint_confidence,
            detection.keypoints_xy,
            detection.keypoint_confidence,
        )
        return float(
            self.config.iou_weight * (1.0 - iou)
            + self.config.center_weight * center_distance
            + self.config.pose_weight * pose_distance
        )


def _bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    top_left = np.maximum(first[:2], second[:2])
    bottom_right = np.minimum(first[2:], second[2:])
    intersection = float(np.prod(np.maximum(bottom_right - top_left, 0.0)))
    first_area = float(np.prod(np.maximum(first[2:] - first[:2], 0.0)))
    second_area = float(np.prod(np.maximum(second[2:] - second[:2], 0.0)))
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _bbox_center(bbox: np.ndarray) -> np.ndarray:
    return (bbox[:2] + bbox[2:]) / 2.0


def _pose_distance(
    first_xy: np.ndarray,
    first_confidence: np.ndarray,
    second_xy: np.ndarray,
    second_confidence: np.ndarray,
) -> float:
    valid = (first_confidence >= 0.2) & (second_confidence >= 0.2)
    if not valid.any():
        return 1.0
    return min(float(np.linalg.norm(first_xy[valid] - second_xy[valid], axis=1).mean()), 1.0)
