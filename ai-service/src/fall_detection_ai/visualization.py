import cv2
import numpy as np

from fall_detection_ai.domain.models import TrackedPose

COCO17_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def draw_tracked_poses(
    frame: np.ndarray,
    observations: list[TrackedPose],
    *,
    confidence_threshold: float = 0.2,
) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    for observation in observations:
        color = _track_color(observation.track_id)
        bbox = observation.bbox_xyxy * np.array([width, height, width, height], dtype=np.float32)
        x1, y1, x2, y2 = bbox.astype(int).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"ID {observation.track_id}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

        points = observation.xy * np.array([width, height], dtype=np.float32)
        points = points.astype(int)
        for first, second in COCO17_EDGES:
            if (
                observation.confidence[first] >= confidence_threshold
                and observation.confidence[second] >= confidence_threshold
            ):
                cv2.line(
                    canvas,
                    tuple(points[first]),
                    tuple(points[second]),
                    color,
                    2,
                    cv2.LINE_AA,
                )
        for joint, confidence in zip(points, observation.confidence, strict=True):
            if confidence >= confidence_threshold:
                cv2.circle(canvas, tuple(joint), 3, color, -1, cv2.LINE_AA)
    return canvas


def _track_color(track_id: int) -> tuple[int, int, int]:
    palette = (
        (50, 205, 50),
        (255, 140, 0),
        (60, 20, 220),
        (255, 180, 40),
        (180, 80, 180),
        (0, 215, 255),
    )
    return palette[(track_id - 1) % len(palette)]
