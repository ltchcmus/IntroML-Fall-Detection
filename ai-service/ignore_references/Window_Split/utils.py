from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


Array = np.ndarray


class EmptySkeletonFileError(ValueError):
    """Raised when a skeleton file has no usable content."""


@dataclass
class SamplerConfig:
    target_frames: int = 32
    mode: str = "offline"
    non_fall_mode: str = "hybrid"
    num_keypoints: int = 17
    transition_radius: int = 3
    min_pre_frames: int = 10
    min_transition_frames: int = 6
    min_post_frames: int = 10
    event_threshold: float = 0.40
    smoothing_window: int = 5
    post_stable_window: int = 6
    motion_weight: float = 0.55
    quality_weight: float = 0.45
    diversity_weight: float = 0.25
    similarity_threshold: float = 0.96
    min_temporal_gap: int = 1

    def validate(self) -> None:
        if self.target_frames <= 0:
            raise ValueError("target_frames must be positive")
        if self.num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive")
        if self.mode not in {"offline", "online"}:
            raise ValueError("mode must be 'offline' or 'online'")
        if self.non_fall_mode not in {"hybrid", "uniform", "center"}:
            raise ValueError("non_fall_mode must be one of: hybrid, uniform, center")


def load_skeleton_file(
    file_path: str | Path,
    num_keypoints: int = 17,
) -> Tuple[Array, Array, Array]:
    """Parse a .skeleton file into xy, confidence, and frame ids.

    Returns:
            xy: shape (M, num_keypoints, 2)
            conf: shape (M, num_keypoints)
            frame_ids: shape (M,)
    """
    path = Path(file_path)
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise EmptySkeletonFileError(f"Empty skeleton file: {path}")

    num_frames = int(float(lines[0]))
    if num_frames <= 0:
        raise ValueError(f"Invalid frame count in {path}: {num_frames}")

    expected_payload = len(lines) - 1
    expected_step = num_keypoints + 1
    if expected_payload < num_frames * expected_step:
        raise ValueError(
            f"Not enough lines in {path}. "
            f"Expected at least {1 + num_frames * expected_step}, got {len(lines)}"
        )

    xy = np.zeros((num_frames, num_keypoints, 2), dtype=np.float32)
    conf = np.zeros((num_frames, num_keypoints), dtype=np.float32)
    frame_ids = np.zeros((num_frames,), dtype=np.int32)

    cursor = 1
    for frame_idx in range(num_frames):
        frame_ids[frame_idx] = int(float(lines[cursor]))
        cursor += 1

        for joint_idx in range(num_keypoints):
            x_str, y_str, c_str, *_ = lines[cursor].split()
            xy[frame_idx, joint_idx, 0] = float(x_str)
            xy[frame_idx, joint_idx, 1] = float(y_str)
            conf[frame_idx, joint_idx] = float(c_str)
            cursor += 1

    return xy, conf, frame_ids


def extract_frame_features(xy: Array, conf: Array) -> Dict[str, Array]:
    """Compute per-frame signals used for event detection and sampling."""
    _validate_pose_inputs(xy, conf)
    num_frames = xy.shape[0]

    motion = np.zeros(num_frames, dtype=np.float32)
    if num_frames > 1:
        delta = np.linalg.norm(np.diff(xy, axis=0), axis=2).mean(axis=1)
        motion[1:] = delta

    acceleration = np.zeros(num_frames, dtype=np.float32)
    if num_frames > 2:
        acceleration[2:] = np.abs(np.diff(motion))[1:]

    quality = conf.mean(axis=1).astype(np.float32)

    bbox_min = np.min(xy, axis=1)
    bbox_max = np.max(xy, axis=1)
    width = bbox_max[:, 0] - bbox_min[:, 0] + 1e-6
    height = bbox_max[:, 1] - bbox_min[:, 1] + 1e-6
    upright_ratio = (height / width).astype(np.float32)

    shoulder_center = xy[:, [5, 6], :].mean(axis=1)
    hip_center = xy[:, [11, 12], :].mean(axis=1)
    hip_y = hip_center[:, 1].astype(np.float32)

    torso_vec = shoulder_center - hip_center
    torso_angle = np.arctan2(
        np.abs(torso_vec[:, 1]), np.abs(torso_vec[:, 0]) + 1e-6
    ).astype(np.float32)

    hip_drop = np.zeros(num_frames, dtype=np.float32)
    hip_drop[1:] = np.maximum(0.0, np.diff(hip_y))

    upright_drop = np.zeros(num_frames, dtype=np.float32)
    upright_drop[1:] = np.maximum(0.0, -np.diff(upright_ratio))

    orientation_change = np.zeros(num_frames, dtype=np.float32)
    orientation_change[1:] = np.abs(np.diff(torso_angle))

    return {
        "motion": motion,
        "acceleration": acceleration,
        "quality": quality,
        "upright_ratio": upright_ratio,
        "hip_y": hip_y,
        "hip_drop": hip_drop,
        "upright_drop": upright_drop,
        "orientation_change": orientation_change,
    }


def detect_pseudo_fall_anchor(
    features: Dict[str, Array], config: SamplerConfig
) -> Tuple[int, Array]:
    """Estimate fall event frame from pose dynamics when frame-level labels are missing."""
    motion_n = _normalize_01(features["motion"])
    acceleration_n = _normalize_01(features["acceleration"])
    hip_drop_n = _normalize_01(features["hip_drop"])
    upright_drop_n = _normalize_01(features["upright_drop"])
    orientation_n = _normalize_01(features["orientation_change"])
    quality_n = _normalize_01(features["quality"])

    raw_event = (
        0.30 * motion_n
        + 0.18 * acceleration_n
        + 0.22 * hip_drop_n
        + 0.20 * upright_drop_n
        + 0.10 * orientation_n
    )
    raw_event *= 0.65 + 0.35 * quality_n
    smooth_event = _smooth_1d(raw_event, config.smoothing_window)

    post_stability = _compute_post_stability(motion_n, config.post_stable_window)
    event_score = 0.85 * smooth_event + 0.15 * post_stability
    anchor = int(np.argmax(event_score))

    if event_score[anchor] < config.event_threshold:
        anchor = int(round((len(event_score) - 1) * 0.60))

    return anchor, event_score.astype(np.float32)


def sample_sequence(
    xy: Array,
    conf: Optional[Array] = None,
    label: str = "fall",
    config: Optional[SamplerConfig] = None,
    anchor_index: Optional[int] = None,
) -> Dict[str, Array | int | bool | None]:
    """Select or interpolate sequence to fixed length using event-aware sampling."""
    if conf is None:
        conf = np.ones(xy.shape[:2], dtype=np.float32)

    _validate_pose_inputs(xy, conf)
    cfg = config or SamplerConfig()
    cfg.validate()

    num_frames = xy.shape[0]
    features = extract_frame_features(xy, conf)
    embeddings = _build_pose_embeddings(xy)

    if num_frames < cfg.target_frames:
        sampled_xy, sampled_conf, timeline_positions, nearest_indices = (
            interpolate_sequence(xy, conf, cfg.target_frames)
        )
        return {
            "selected_indices": nearest_indices,
            "sampled_xy": sampled_xy,
            "sampled_conf": sampled_conf,
            "event_score": np.zeros(num_frames, dtype=np.float32),
            "anchor_index": None,
            "is_interpolated": True,
            "timeline_positions": timeline_positions,
        }

    label_norm = label.strip().lower()
    if label_norm in {"fall", "fallen", "positive", "1", "true"}:
        if anchor_index is None:
            anchor_index, event_score = detect_pseudo_fall_anchor(features, cfg)
        else:
            event_score = np.zeros(num_frames, dtype=np.float32)

        selected_indices = _sample_fall_indices(
            num_frames=num_frames,
            anchor_index=int(anchor_index),
            event_score=event_score,
            features=features,
            embeddings=embeddings,
            config=cfg,
        )
    else:
        event_score = np.zeros(num_frames, dtype=np.float32)
        anchor_index = None
        selected_indices = _sample_non_fall_indices(
            num_frames=num_frames,
            features=features,
            embeddings=embeddings,
            config=cfg,
        )

    sampled_xy = xy[selected_indices]
    sampled_conf = conf[selected_indices]

    return {
        "selected_indices": selected_indices.astype(np.int32),
        "sampled_xy": sampled_xy.astype(np.float32),
        "sampled_conf": sampled_conf.astype(np.float32),
        "event_score": event_score.astype(np.float32),
        "anchor_index": anchor_index,
        "is_interpolated": False,
        "timeline_positions": selected_indices.astype(np.float32),
    }


def sample_file(
    file_path: str | Path,
    label: str = "fall",
    config: Optional[SamplerConfig] = None,
    anchor_index: Optional[int] = None,
) -> Dict[str, Array | int | bool | None]:
    """Load a file and return sampled 32-frame sequence with diagnostics."""
    cfg = config or SamplerConfig()
    xy, conf, frame_ids = load_skeleton_file(file_path, num_keypoints=cfg.num_keypoints)
    result = sample_sequence(
        xy=xy, conf=conf, label=label, config=cfg, anchor_index=anchor_index
    )

    selected_indices = result["selected_indices"]
    if isinstance(selected_indices, np.ndarray):
        result["selected_frame_ids"] = frame_ids[
            np.clip(selected_indices, 0, len(frame_ids) - 1)
        ]
    result["source_frame_ids"] = frame_ids
    return result


def write_skeleton_file(
    file_path: str | Path,
    xy: Array,
    conf: Array,
    frame_ids: Optional[Array] = None,
) -> Path:
    """Write sampled pose data back to .skeleton text format."""
    _validate_pose_inputs(xy, conf)
    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_frames = xy.shape[0]
    if frame_ids is None:
        frame_ids_arr = np.arange(num_frames, dtype=np.int32)
    else:
        frame_ids_arr = np.asarray(frame_ids, dtype=np.int32)
        if frame_ids_arr.shape[0] != num_frames:
            raise ValueError(
                f"frame_ids length must match number of frames: {frame_ids_arr.shape[0]} vs {num_frames}"
            )

    lines: List[str] = [str(num_frames)]
    for frame_idx in range(num_frames):
        lines.append(str(int(frame_ids_arr[frame_idx])))
        for joint_idx in range(xy.shape[1]):
            x = float(xy[frame_idx, joint_idx, 0])
            y = float(xy[frame_idx, joint_idx, 1])
            c = float(conf[frame_idx, joint_idx])
            lines.append(f"{x:.6f} {y:.6f} {c:.6f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def interpolate_sequence(
    xy: Array, conf: Array, target_frames: int
) -> Tuple[Array, Array, Array, Array]:
    """Temporal interpolation for clips shorter than target_frames."""
    _validate_pose_inputs(xy, conf)
    num_frames, num_keypoints, _ = xy.shape
    old_t = np.arange(num_frames, dtype=np.float32)
    new_t = np.linspace(0.0, float(num_frames - 1), target_frames, dtype=np.float32)

    out_xy = np.empty((target_frames, num_keypoints, 2), dtype=np.float32)
    out_conf = np.empty((target_frames, num_keypoints), dtype=np.float32)

    for joint_idx in range(num_keypoints):
        out_xy[:, joint_idx, 0] = np.interp(new_t, old_t, xy[:, joint_idx, 0])
        out_xy[:, joint_idx, 1] = np.interp(new_t, old_t, xy[:, joint_idx, 1])
        out_conf[:, joint_idx] = np.interp(new_t, old_t, conf[:, joint_idx])

    nearest_indices = np.rint(new_t).astype(np.int32)
    return out_xy, out_conf, new_t, nearest_indices


def summarize_selection(
    selected_indices: Array, total_frames: int, anchor_index: Optional[int]
) -> Dict[str, int]:
    """Simple counters to validate temporal coverage around the event."""
    selected = np.sort(np.asarray(selected_indices, dtype=np.int32))
    if anchor_index is None:
        return {
            "total_frames": int(total_frames),
            "selected_frames": int(len(selected)),
            "first_selected": int(selected[0]),
            "last_selected": int(selected[-1]),
        }

    pre = int(np.sum(selected < anchor_index))
    post = int(np.sum(selected > anchor_index))
    trans = int(np.sum(selected == anchor_index))
    return {
        "total_frames": int(total_frames),
        "selected_frames": int(len(selected)),
        "pre_frames": pre,
        "transition_frames": trans,
        "post_frames": post,
    }


def load_env_file(env_path: str | Path = ".env") -> Dict[str, str]:
    """Load key-value pairs from a .env file without extra dependencies."""
    path = Path(env_path)
    if not path.exists():
        return {}

    env: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def _env_int(env: Dict[str, str], key: str, default: int) -> int:
    return int(env.get(key, str(default)))


def _env_float(env: Dict[str, str], key: str, default: float) -> float:
    return float(env.get(key, str(default)))


def _parse_label_map(raw_json: str) -> Dict[str, str]:
    raw = (raw_json or "{}").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(
            "LABEL_MAP_JSON must be a JSON object mapping file name to label"
        )
    label_map: Dict[str, str] = {}
    for key, value in parsed.items():
        label_map[str(key)] = str(value)
    return label_map


def _build_config_from_namespace(args: argparse.Namespace) -> SamplerConfig:
    return SamplerConfig(
        target_frames=int(args.target_frames),
        mode=str(args.mode),
        non_fall_mode=str(args.non_fall_mode),
        num_keypoints=int(args.num_keypoints),
        transition_radius=int(args.transition_radius),
        min_pre_frames=int(args.min_pre_frames),
        min_transition_frames=int(args.min_transition_frames),
        min_post_frames=int(args.min_post_frames),
        event_threshold=float(args.event_threshold),
        smoothing_window=int(args.smoothing_window),
        post_stable_window=int(args.post_stable_window),
        motion_weight=float(args.motion_weight),
        quality_weight=float(args.quality_weight),
        diversity_weight=float(args.diversity_weight),
        similarity_threshold=float(args.similarity_threshold),
        min_temporal_gap=int(args.min_temporal_gap),
    )


def _build_arg_parser(env: Dict[str, str]) -> argparse.ArgumentParser:
    defaults = SamplerConfig()
    parser = argparse.ArgumentParser(
        description="Adaptive 32-frame sampler for fall detection"
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env file")
    parser.add_argument(
        "--input-file",
        default=env.get("INPUT_FILE", ""),
        help="Single .skeleton file to process. If set, --sample-dir is ignored.",
    )
    parser.add_argument(
        "--sample-dir",
        default=env.get("SAMPLE_DIR", "sample"),
        help="Input skeleton folder",
    )
    parser.add_argument(
        "--out-dir", default=env.get("OUT_DIR", "artifacts"), help="Output folder"
    )
    parser.add_argument(
        "--output-format",
        default=env.get("OUTPUT_FORMAT", "skeleton"),
        choices=["skeleton", "npz", "both"],
        help="Output type: skeleton, npz, or both",
    )
    parser.add_argument(
        "--default-label",
        default=env.get("DEFAULT_LABEL", "fall"),
        help="Default clip label",
    )
    parser.add_argument(
        "--label-map-json",
        default=env.get("LABEL_MAP_JSON", "{}"),
        help='JSON dict like {"clip1.skeleton": "non-fall"}',
    )

    parser.add_argument(
        "--target-frames",
        type=int,
        default=_env_int(env, "TARGET_FRAMES", defaults.target_frames),
    )
    parser.add_argument(
        "--mode", default=env.get("MODE", defaults.mode), choices=["offline", "online"]
    )
    parser.add_argument(
        "--non-fall-mode",
        default=env.get("NON_FALL_MODE", defaults.non_fall_mode),
        choices=["hybrid", "uniform", "center"],
    )
    parser.add_argument(
        "--num-keypoints",
        type=int,
        default=_env_int(env, "NUM_KEYPOINTS", defaults.num_keypoints),
    )
    parser.add_argument(
        "--transition-radius",
        type=int,
        default=_env_int(env, "TRANSITION_RADIUS", defaults.transition_radius),
    )
    parser.add_argument(
        "--min-pre-frames",
        type=int,
        default=_env_int(env, "MIN_PRE_FRAMES", defaults.min_pre_frames),
    )
    parser.add_argument(
        "--min-transition-frames",
        type=int,
        default=_env_int(env, "MIN_TRANSITION_FRAMES", defaults.min_transition_frames),
    )
    parser.add_argument(
        "--min-post-frames",
        type=int,
        default=_env_int(env, "MIN_POST_FRAMES", defaults.min_post_frames),
    )
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=_env_float(env, "EVENT_THRESHOLD", defaults.event_threshold),
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=_env_int(env, "SMOOTHING_WINDOW", defaults.smoothing_window),
    )
    parser.add_argument(
        "--post-stable-window",
        type=int,
        default=_env_int(env, "POST_STABLE_WINDOW", defaults.post_stable_window),
    )
    parser.add_argument(
        "--motion-weight",
        type=float,
        default=_env_float(env, "MOTION_WEIGHT", defaults.motion_weight),
    )
    parser.add_argument(
        "--quality-weight",
        type=float,
        default=_env_float(env, "QUALITY_WEIGHT", defaults.quality_weight),
    )
    parser.add_argument(
        "--diversity-weight",
        type=float,
        default=_env_float(env, "DIVERSITY_WEIGHT", defaults.diversity_weight),
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=_env_float(env, "SIMILARITY_THRESHOLD", defaults.similarity_threshold),
    )
    parser.add_argument(
        "--min-temporal-gap",
        type=int,
        default=_env_int(env, "MIN_TEMPORAL_GAP", defaults.min_temporal_gap),
    )
    return parser


def _resolve_input_files(args: argparse.Namespace) -> List[Path]:
    raw_input_file = str(getattr(args, "input_file", "")).strip()
    if raw_input_file:
        input_path = Path(raw_input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        if input_path.is_dir():
            raise IsADirectoryError(
                f"--input-file expects a file but got directory: {input_path}"
            )
        if input_path.suffix.lower() != ".skeleton":
            raise ValueError(f"Input file must end with .skeleton: {input_path}")
        return [input_path]

    sample_dir = Path(args.sample_dir)
    if not sample_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {sample_dir}")
    if not sample_dir.is_dir():
        raise NotADirectoryError(f"--sample-dir must be a directory: {sample_dir}")

    files = sorted(sample_dir.glob("*.skeleton"))
    if not files:
        raise FileNotFoundError(f"No .skeleton files found in folder: {sample_dir}")
    return files


def run_cli(args: argparse.Namespace) -> Dict[str, Path | int]:
    config = _build_config_from_namespace(args)
    config.validate()
    input_files = _resolve_input_files(args)
    output_format = str(args.output_format).strip().lower()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_map = _parse_label_map(args.label_map_json)
    default_label = str(args.default_label)

    rows: List[Dict[str, object]] = []
    empty_deleted = 0
    skipped = 0
    total_files = len(input_files)

    for index, file_path in enumerate(input_files, start=1):
        label = label_map.get(file_path.name, default_label)
        print(f"[{index}/{total_files}] Processing: {file_path.name} (label={label})")
        try:
            result = sample_file(file_path=file_path, label=label, config=config)
        except EmptySkeletonFileError as exc:
            skipped += 1
            print(f"[WARN] {exc}")
            try:
                file_path.unlink()
                empty_deleted += 1
                print(f"[INFO] Deleted empty file: {file_path}")
            except OSError as unlink_exc:
                print(f"[WARN] Failed to delete empty file: {file_path} ({unlink_exc})")
            continue

        summary = summarize_selection(
            selected_indices=np.asarray(result["selected_indices"]),
            total_frames=len(np.asarray(result["source_frame_ids"])),
            anchor_index=(
                result["anchor_index"]
                if isinstance(result["anchor_index"], (int, type(None)))
                else None
            ),
        )

        anchor_val = (
            -1 if result["anchor_index"] is None else int(result["anchor_index"])
        )
        selected_frame_ids = np.asarray(
            result.get(
                "selected_frame_ids",
                np.arange(len(result["selected_indices"]), dtype=np.int32),
            ),
            dtype=np.int32,
        )

        row: Dict[str, object] = {
            "file_name": file_path.name,
            "label": label,
            "total_frames": int(summary["total_frames"]),
            "selected_frames": int(summary["selected_frames"]),
            "anchor_index": anchor_val,
            "is_interpolated": bool(result["is_interpolated"]),
        }

        if output_format in {"skeleton", "both"}:
            out_skeleton = out_dir / file_path.name
            write_skeleton_file(
                file_path=out_skeleton,
                xy=np.asarray(result["sampled_xy"]),
                conf=np.asarray(result["sampled_conf"]),
                frame_ids=selected_frame_ids,
            )
            row["skeleton_path"] = str(out_skeleton)

        if output_format in {"npz", "both"}:
            out_npz = out_dir / f"{file_path.stem}.npz"
            np.savez_compressed(
                out_npz,
                sampled_xy=result["sampled_xy"],
                sampled_conf=result["sampled_conf"],
                selected_indices=result["selected_indices"],
                source_frame_ids=result["source_frame_ids"],
                selected_frame_ids=selected_frame_ids,
                event_score=result["event_score"],
                anchor_index=np.array([anchor_val], dtype=np.int32),
            )
            row["npz_path"] = str(out_npz)

        if "pre_frames" in summary:
            row["pre_frames"] = int(summary["pre_frames"])
            row["transition_frames"] = int(summary["transition_frames"])
            row["post_frames"] = int(summary["post_frames"])
        rows.append(row)
        print(
            f"[OK] {file_path.name}: selected {int(summary['selected_frames'])}/"
            f"{int(summary['total_frames'])} frames"
        )

    report_csv = out_dir / "sampling_report.csv"
    report_json = out_dir / "sampling_report.json"
    all_keys = sorted({key for row in rows for key in row.keys()})

    with report_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)

    with report_json.open("w", encoding="utf-8") as json_file:
        json.dump(rows, json_file, ensure_ascii=False, indent=2)

    return {
        "processed": len(rows),
        "skipped": skipped,
        "deleted_empty": empty_deleted,
        "out_dir": out_dir,
        "report_csv": report_csv,
        "report_json": report_json,
        "input_count": len(input_files),
    }


def main(argv: Optional[List[str]] = None) -> int:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--env-file", default=".env")
    boot_args, _ = bootstrap.parse_known_args(argv)

    env = load_env_file(boot_args.env_file)
    os.environ.update(env)

    parser = _build_arg_parser(env)
    args = parser.parse_args(argv)
    result = run_cli(args)

    if str(args.input_file).strip():
        print(f"Input file: {Path(args.input_file)}")
    else:
        print(f"Input folder: {Path(args.sample_dir)}")
    print(f"Output format: {args.output_format}")
    print(f"Input files matched: {result['input_count']}")
    print(f"Processed {result['processed']} clips")
    print(f"Skipped clips: {result['skipped']}")
    print(f"Empty files deleted: {result['deleted_empty']}")
    print(f"Output directory: {result['out_dir']}")
    print(f"CSV report: {result['report_csv']}")
    print(f"JSON report: {result['report_json']}")
    return 0


def _sample_fall_indices(
    num_frames: int,
    anchor_index: int,
    event_score: Array,
    features: Dict[str, Array],
    embeddings: Array,
    config: SamplerConfig,
) -> Array:
    pre_start = 0
    pre_end = max(anchor_index - config.transition_radius, 0)
    trans_start = pre_end
    trans_end = min(anchor_index + config.transition_radius + 1, num_frames)
    post_start = trans_end

    pre_indices = np.arange(pre_start, pre_end, dtype=np.int32)
    trans_indices = np.arange(trans_start, trans_end, dtype=np.int32)
    post_indices = np.arange(post_start, num_frames, dtype=np.int32)

    quotas = _allocate_region_quotas(
        lengths={
            "pre": len(pre_indices),
            "transition": len(trans_indices),
            "post": len(post_indices),
        },
        mins={
            "pre": config.min_pre_frames,
            "transition": config.min_transition_frames,
            "post": config.min_post_frames,
        },
        target=config.target_frames,
    )

    motion_n = _normalize_01(features["motion"])
    quality_n = _normalize_01(features["quality"])
    event_n = _normalize_01(event_score)
    proximity = 1.0 - np.clip(
        np.abs(np.arange(num_frames) - anchor_index)
        / (config.transition_radius * 4 + 1),
        0.0,
        1.0,
    )
    base_scores = (
        config.motion_weight * motion_n
        + config.quality_weight * quality_n
        + 0.25 * event_n
        + 0.15 * proximity.astype(np.float32)
    )

    selected: List[int] = []
    selected.extend(
        _select_indices_in_bins(
            candidate_indices=pre_indices,
            quota=quotas["pre"],
            base_scores=base_scores,
            embeddings=embeddings,
            selected_global=selected,
            config=config,
        )
    )
    selected.extend(
        _select_indices_in_bins(
            candidate_indices=trans_indices,
            quota=quotas["transition"],
            base_scores=base_scores,
            embeddings=embeddings,
            selected_global=selected,
            config=config,
        )
    )
    selected.extend(
        _select_indices_in_bins(
            candidate_indices=post_indices,
            quota=quotas["post"],
            base_scores=base_scores,
            embeddings=embeddings,
            selected_global=selected,
            config=config,
        )
    )

    selected = _fill_to_target(
        selected=selected,
        target=config.target_frames,
        num_frames=num_frames,
        base_scores=base_scores,
        embeddings=embeddings,
        config=config,
    )
    return np.asarray(sorted(selected), dtype=np.int32)


def _sample_non_fall_indices(
    num_frames: int,
    features: Dict[str, Array],
    embeddings: Array,
    config: SamplerConfig,
) -> Array:
    if config.non_fall_mode == "uniform":
        return np.rint(np.linspace(0, num_frames - 1, config.target_frames)).astype(
            np.int32
        )

    if config.non_fall_mode == "center":
        center = num_frames // 2
        half = config.target_frames // 2
        start = max(0, center - half)
        end = min(num_frames, start + config.target_frames)
        start = max(0, end - config.target_frames)
        return np.arange(start, end, dtype=np.int32)

    motion_n = _normalize_01(features["motion"])
    quality_n = _normalize_01(features["quality"])
    base_scores = config.motion_weight * motion_n + config.quality_weight * quality_n

    selected = _select_indices_in_bins(
        candidate_indices=np.arange(num_frames, dtype=np.int32),
        quota=config.target_frames,
        base_scores=base_scores,
        embeddings=embeddings,
        selected_global=[],
        config=config,
    )

    selected = _fill_to_target(
        selected=selected,
        target=config.target_frames,
        num_frames=num_frames,
        base_scores=base_scores,
        embeddings=embeddings,
        config=config,
    )
    return np.asarray(sorted(selected), dtype=np.int32)


def _select_indices_in_bins(
    candidate_indices: Array,
    quota: int,
    base_scores: Array,
    embeddings: Array,
    selected_global: List[int],
    config: SamplerConfig,
) -> List[int]:
    candidates = np.asarray(candidate_indices, dtype=np.int32)
    if quota <= 0 or candidates.size == 0:
        return []

    if candidates.size <= quota:
        chosen = [int(idx) for idx in candidates.tolist()]
        selected_global.extend(chosen)
        return chosen

    chosen: List[int] = []
    boundaries = np.linspace(0, candidates.size, quota + 1, dtype=np.int32)

    for bin_idx in range(quota):
        start = int(boundaries[bin_idx])
        end = int(boundaries[bin_idx + 1])
        if end <= start:
            end = min(start + 1, candidates.size)
        if start >= candidates.size:
            continue

        bucket = candidates[start:end]
        best_idx = _pick_best_index(
            bucket=bucket,
            base_scores=base_scores,
            embeddings=embeddings,
            selected=selected_global,
            config=config,
        )
        if best_idx is None:
            continue
        if best_idx in selected_global:
            continue

        selected_global.append(best_idx)
        chosen.append(best_idx)

    if len(chosen) < quota:
        remaining = [
            int(i) for i in candidates.tolist() if int(i) not in selected_global
        ]
        scored_remaining = sorted(
            remaining,
            key=lambda idx: _adjusted_score(
                idx, base_scores, embeddings, selected_global, config
            ),
            reverse=True,
        )
        for idx in scored_remaining:
            selected_global.append(idx)
            chosen.append(idx)
            if len(chosen) >= quota:
                break

    return chosen


def _pick_best_index(
    bucket: Array,
    base_scores: Array,
    embeddings: Array,
    selected: List[int],
    config: SamplerConfig,
) -> Optional[int]:
    best_idx: Optional[int] = None
    best_score = -1e9

    for idx in bucket.tolist():
        idx_int = int(idx)
        score = _adjusted_score(idx_int, base_scores, embeddings, selected, config)
        if score > best_score:
            best_score = score
            best_idx = idx_int

    return best_idx


def _adjusted_score(
    idx: int,
    base_scores: Array,
    embeddings: Array,
    selected: List[int],
    config: SamplerConfig,
) -> float:
    score = float(base_scores[idx])
    score -= _diversity_penalty(idx, embeddings, selected, config)
    score -= _temporal_penalty(idx, selected, config)
    return score


def _diversity_penalty(
    idx: int, embeddings: Array, selected: List[int], config: SamplerConfig
) -> float:
    if not selected:
        return 0.0

    sims = embeddings[selected] @ embeddings[idx]
    max_sim = float(np.max(sims))
    if max_sim <= config.similarity_threshold:
        return 0.0

    denom = max(1e-6, 1.0 - config.similarity_threshold)
    return config.diversity_weight * (max_sim - config.similarity_threshold) / denom


def _temporal_penalty(idx: int, selected: List[int], config: SamplerConfig) -> float:
    if not selected:
        return 0.0
    min_gap = min(abs(idx - chosen) for chosen in selected)
    if min_gap > config.min_temporal_gap:
        return 0.0
    return float((config.min_temporal_gap - min_gap + 1) * 0.40)


def _fill_to_target(
    selected: List[int],
    target: int,
    num_frames: int,
    base_scores: Array,
    embeddings: Array,
    config: SamplerConfig,
) -> List[int]:
    unique_selected = list(dict.fromkeys(int(idx) for idx in selected))
    if len(unique_selected) >= target:
        return unique_selected[:target]

    remaining = [idx for idx in range(num_frames) if idx not in unique_selected]
    ranked = sorted(
        remaining,
        key=lambda idx: _adjusted_score(
            idx, base_scores, embeddings, unique_selected, config
        ),
        reverse=True,
    )
    for idx in ranked:
        unique_selected.append(idx)
        if len(unique_selected) >= target:
            break

    return unique_selected


def _allocate_region_quotas(
    lengths: Dict[str, int], mins: Dict[str, int], target: int
) -> Dict[str, int]:
    quotas = {name: min(lengths[name], max(0, mins.get(name, 0))) for name in lengths}
    allocated = sum(quotas.values())

    if allocated > target:
        over = allocated - target
        reducible = sorted(quotas.keys(), key=lambda name: quotas[name], reverse=True)
        for name in reducible:
            if over <= 0:
                break
            dec = min(over, quotas[name])
            quotas[name] -= dec
            over -= dec

    remaining = target - sum(quotas.values())
    while remaining > 0:
        capacities = {name: lengths[name] - quotas[name] for name in lengths}
        feasible = [name for name, cap in capacities.items() if cap > 0]
        if not feasible:
            break
        best = max(feasible, key=lambda name: capacities[name])
        quotas[best] += 1
        remaining -= 1

    return quotas


def _build_pose_embeddings(xy: Array) -> Array:
    centered = xy - xy.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(centered, axis=2).mean(axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-6)
    normalized = centered / scale[:, :, None]
    flat = normalized.reshape(normalized.shape[0], -1)
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-6)
    return (flat / norm).astype(np.float32)


def _compute_post_stability(motion_normalized: Array, window: int) -> Array:
    num_frames = len(motion_normalized)
    stability = np.zeros(num_frames, dtype=np.float32)
    if num_frames <= 1:
        return stability

    for idx in range(num_frames):
        start = idx + 1
        end = min(num_frames, start + max(1, window))
        if start >= end:
            continue
        stability[idx] = 1.0 - float(np.mean(motion_normalized[start:end]))

    return np.clip(stability, 0.0, 1.0)


def _normalize_01(values: Array) -> Array:
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    if v_max - v_min < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - v_min) / (v_max - v_min)).astype(np.float32)


def _smooth_1d(values: Array, window_size: int) -> Array:
    w = max(1, int(window_size))
    if w == 1 or values.size <= 2:
        return values.astype(np.float32)

    kernel = np.ones(w, dtype=np.float32) / float(w)
    padded = np.pad(values.astype(np.float32), (w // 2, w - 1 - w // 2), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed.astype(np.float32)


def _validate_pose_inputs(xy: Array, conf: Array) -> None:
    if xy.ndim != 3:
        raise ValueError(f"xy must have shape (M, K, 2), got {xy.shape}")
    if conf.ndim != 2:
        raise ValueError(f"conf must have shape (M, K), got {conf.shape}")
    if xy.shape[0] != conf.shape[0] or xy.shape[1] != conf.shape[1]:
        raise ValueError(f"xy and conf shape mismatch: {xy.shape} vs {conf.shape}")
    if xy.shape[2] != 2:
        raise ValueError(f"xy last dimension must be 2, got {xy.shape[2]}")


__all__ = [
    "SamplerConfig",
    "detect_pseudo_fall_anchor",
    "extract_frame_features",
    "interpolate_sequence",
    "load_env_file",
    "load_skeleton_file",
    "main",
    "run_cli",
    "sample_file",
    "sample_sequence",
    "summarize_selection",
    "write_skeleton_file",
]


if __name__ == "__main__":
    raise SystemExit(main())
