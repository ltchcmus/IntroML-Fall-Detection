import argparse
from pathlib import Path

import cv2

from fall_detection_ai.api.dependencies import get_pipeline_service
from fall_detection_ai.core.config import settings
from fall_detection_ai.visualization import draw_tracked_poses


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a video with pose skeletons and multi-person track IDs."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tracker", choices=["custom", "bytetrack"], default="bytetrack")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pipeline = get_pipeline_service()
    writer: cv2.VideoWriter | None = None

    def write_frame(frame, observations) -> None:
        nonlocal writer
        if writer is None:
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(args.output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                settings.processing_fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open output video: {args.output}")
        writer.write(
            draw_tracked_poses(
                frame,
                observations,
                confidence_threshold=settings.keypoint_confidence_threshold,
            )
        )

    try:
        result = pipeline.tracking_service.track_video(
            args.input,
            on_frame=write_frame,
            backend=args.tracker,
        )
    finally:
        if writer is not None:
            writer.release()

    print(
        f"tracker={args.tracker} tracks={len(result.tracks)} "
        f"frames={result.metadata.processed_frames} "
        f"total_ms={result.timing.total_ms:.2f}"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
