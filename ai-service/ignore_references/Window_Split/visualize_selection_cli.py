from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

import sampler_cli
import utils


COCO17_EDGES: List[Tuple[int, int]] = [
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
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export MP4 videos to inspect which frames are selected by the sampler."
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env")
    parser.add_argument(
        "--input",
        default="",
        help="Input file or folder. File: one .skeleton. Folder: all .skeleton files.",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts_viz",
        help="Output folder for MP4 videos and report files.",
    )
    parser.add_argument(
        "--render-mode",
        default="full",
        choices=["full", "selected-only"],
        help="full = render all source frames, selected-only = render only selected frames.",
    )
    parser.add_argument("--fps", type=int, default=10, help="Output video FPS.")
    parser.add_argument("--width", type=int, default=1280, help="Video width in pixels.")
    parser.add_argument("--height", type=int, default=720, help="Video height in pixels.")
    parser.add_argument(
        "--hold-selected",
        type=int,
        default=3,
        help="In selected-only mode, duplicate each selected frame this many times.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.05,
        help="Minimum confidence to draw joints/edges.",
    )
    parser.add_argument("--line-thickness", type=int, default=2, help="Skeleton line thickness.")
    parser.add_argument("--joint-radius", type=int, default=3, help="Joint circle radius.")
    parser.add_argument("--default-label", default="", help="Override default label.")
    parser.add_argument("--label-map-json", default="", help="Override label map JSON.")
    parser.add_argument(
        "--profile",
        default="",
        choices=["", "balanced", "high-recall", "dedup"],
        help="Quick preset profile for sampling params.",
    )
    parser.add_argument(
        "--print-command",
        action="store_true",
        help="Print underlying sampler arguments before processing.",
    )
    return parser


def _prepare_sampling_args(args: argparse.Namespace, passthrough: Sequence[str]) -> argparse.Namespace:
    bridge = argparse.Namespace(
        env_file=args.env_file,
        input=args.input,
        out_dir="",
        output_format="",
        default_label=args.default_label,
        label_map_json=args.label_map_json,
        profile=args.profile,
        print_command=False,
    )
    utils_argv = sampler_cli.build_utils_argv(bridge, list(passthrough))

    if args.print_command:
        print("python utils.py", " ".join(utils_argv))

    env = utils.load_env_file(args.env_file)
    parser = utils._build_arg_parser(env)
    return parser.parse_args(utils_argv)


def _normalize_points(xy: np.ndarray, conf: np.ndarray, conf_threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid_mask = conf >= conf_threshold
    if not np.any(valid_mask):
        valid_mask = np.ones_like(conf, dtype=bool)

    x_all = xy[:, :, 0][valid_mask]
    y_all = xy[:, :, 1][valid_mask]

    xmin = float(np.min(x_all))
    xmax = float(np.max(x_all))
    ymin = float(np.min(y_all))
    ymax = float(np.max(y_all))

    if xmax - xmin < 1e-8:
        xmax = xmin + 1.0
    if ymax - ymin < 1e-8:
        ymax = ymin + 1.0

    return (
        np.array([xmin, xmax], dtype=np.float32),
        np.array([ymin, ymax], dtype=np.float32),
        valid_mask,
    )


def _project_pose(
    pose_xy: np.ndarray,
    x_range: np.ndarray,
    y_range: np.ndarray,
    width: int,
    height: int,
    margin: int,
) -> np.ndarray:
    usable_w = max(1, width - 2 * margin)
    usable_h = max(1, height - 2 * margin)

    x_norm = (pose_xy[:, 0] - x_range[0]) / max(1e-6, float(x_range[1] - x_range[0]))
    y_norm = (pose_xy[:, 1] - y_range[0]) / max(1e-6, float(y_range[1] - y_range[0]))

    x_pix = margin + x_norm * usable_w
    y_pix = margin + y_norm * usable_h
    pts = np.stack([x_pix, y_pix], axis=1)
    return pts.astype(np.int32)


def _draw_timeline(
    canvas: np.ndarray,
    frame_index: int,
    total_frames: int,
    selected_indices: np.ndarray,
    anchor_index: int | None,
) -> None:
    h, w = canvas.shape[:2]
    y = h - 40
    x0 = 60
    x1 = w - 60
    width_line = max(1, x1 - x0)

    cv2.line(canvas, (x0, y), (x1, y), (180, 180, 180), 2)

    if total_frames > 1:
        for idx in selected_indices.tolist():
            t = idx / float(total_frames - 1)
            xs = int(x0 + t * width_line)
            cv2.line(canvas, (xs, y - 8), (xs, y + 8), (0, 165, 255), 2)

        if anchor_index is not None and 0 <= anchor_index < total_frames:
            t_anchor = anchor_index / float(total_frames - 1)
            xa = int(x0 + t_anchor * width_line)
            cv2.line(canvas, (xa, y - 12), (xa, y + 12), (40, 40, 220), 2)

        t_curr = frame_index / float(total_frames - 1)
        xc = int(x0 + t_curr * width_line)
        cv2.circle(canvas, (xc, y), 6, (255, 255, 255), -1)


def _render_video_for_file(
    file_path: Path,
    result: Dict[str, object],
    xy: np.ndarray,
    conf: np.ndarray,
    frame_ids: np.ndarray,
    out_path: Path,
    render_mode: str,
    fps: int,
    width: int,
    height: int,
    hold_selected: int,
    conf_threshold: float,
    line_thickness: int,
    joint_radius: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(max(1, fps)),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {out_path}")

    selected_indices = np.asarray(result["selected_indices"], dtype=np.int32)
    selected_set = set(int(v) for v in selected_indices.tolist())
    anchor_index = result.get("anchor_index")
    anchor_index = int(anchor_index) if isinstance(anchor_index, int) else None

    x_range, y_range, _ = _normalize_points(xy, conf, conf_threshold)

    if render_mode == "selected-only":
        frame_sequence: List[int] = []
        repeat = max(1, int(hold_selected))
        for idx in selected_indices.tolist():
            frame_sequence.extend([int(idx)] * repeat)
    else:
        frame_sequence = list(range(xy.shape[0]))

    total_frames = xy.shape[0]
    for idx in frame_sequence:
        pose_xy = xy[idx]
        pose_conf = conf[idx]
        points = _project_pose(pose_xy, x_range, y_range, width, height, margin=70)

        canvas = np.full((height, width, 3), 245, dtype=np.uint8)
        selected_flag = idx in selected_set

        main_color = (0, 140, 255) if selected_flag else (180, 110, 50)
        joint_color = (0, 200, 0) if selected_flag else (110, 110, 110)

        for a, b in COCO17_EDGES:
            if pose_conf[a] >= conf_threshold and pose_conf[b] >= conf_threshold:
                pa = tuple(points[a].tolist())
                pb = tuple(points[b].tolist())
                cv2.line(canvas, pa, pb, main_color, int(max(1, line_thickness)))

        for joint_idx in range(points.shape[0]):
            if pose_conf[joint_idx] < conf_threshold:
                continue
            cv2.circle(canvas, tuple(points[joint_idx].tolist()), int(max(1, joint_radius)), joint_color, -1)

        line1 = f"{file_path.name}"
        line2 = f"frame_idx={idx} source_frame={int(frame_ids[idx])} selected={'yes' if selected_flag else 'no'}"
        line3 = f"anchor={anchor_index if anchor_index is not None else 'none'} selected_total={len(selected_indices)}"
        cv2.putText(canvas, line1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, line2, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(canvas, line3, (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (40, 40, 40), 2, cv2.LINE_AA)

        _draw_timeline(
            canvas=canvas,
            frame_index=int(idx),
            total_frames=int(total_frames),
            selected_indices=selected_indices,
            anchor_index=anchor_index,
        )

        writer.write(canvas)

    writer.release()


def run(args: argparse.Namespace, passthrough: Sequence[str]) -> int:
    sample_args = _prepare_sampling_args(args, passthrough)
    config = utils._build_config_from_namespace(sample_args)
    config.validate()

    input_files = utils._resolve_input_files(sample_args)
    label_map = utils._parse_label_map(sample_args.label_map_json)
    default_label = str(sample_args.default_label)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for file_path in input_files:
        xy, conf, frame_ids = utils.load_skeleton_file(file_path, num_keypoints=config.num_keypoints)
        label = label_map.get(file_path.name, default_label)
        result = utils.sample_file(file_path=file_path, label=label, config=config)

        suffix = "selection" if args.render_mode == "full" else "selected_only"
        out_video = out_dir / f"{file_path.stem}_{suffix}.mp4"

        _render_video_for_file(
            file_path=file_path,
            result=result,
            xy=xy,
            conf=conf,
            frame_ids=frame_ids,
            out_path=out_video,
            render_mode=args.render_mode,
            fps=args.fps,
            width=args.width,
            height=args.height,
            hold_selected=args.hold_selected,
            conf_threshold=args.conf_threshold,
            line_thickness=args.line_thickness,
            joint_radius=args.joint_radius,
        )

        rows.append(
            {
                "file_name": file_path.name,
                "label": label,
                "total_frames": int(xy.shape[0]),
                "selected_frames": int(len(np.asarray(result["selected_indices"]))),
                "anchor_index": -1 if result["anchor_index"] is None else int(result["anchor_index"]),
                "render_mode": args.render_mode,
                "fps": int(args.fps),
                "video_path": str(out_video),
            }
        )

    csv_path = out_dir / "visualization_report.csv"
    json_path = out_dir / "visualization_report.json"

    if rows:
        keys = sorted({k for row in rows for k in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Processed files: {len(rows)}")
    print(f"Render mode: {args.render_mode}")
    print(f"Output folder: {out_dir}")
    print(f"CSV report: {csv_path}")
    print(f"JSON report: {json_path}")
    return 0


def main() -> int:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()
    return run(args, passthrough)


if __name__ == "__main__":
    raise SystemExit(main())
