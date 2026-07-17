import argparse
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import httpx

TIMING_FIELDS = (
    "upload_read_ms",
    "video_decode_ms",
    "pose_tracking_ms",
    "track_aggregation_ms",
    "preprocessing_ms",
    "model_inference_ms",
    "pipeline_ms",
    "api_total_ms",
    "client_total_ms",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Backend AI stages through the real HTTP API."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/api/v1/predictions/video",
    )
    parser.add_argument(
        "--trackers",
        nargs="+",
        choices=["custom", "bytetrack"],
        default=["custom", "bytetrack"],
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-api-ms", type=float)
    parser.add_argument("--output-json", type=Path)
    return parser


def _request(
    client: httpx.Client,
    url: str,
    video_bytes: bytes,
    filename: str,
    tracker: str,
) -> dict:
    started = perf_counter()
    response = client.post(
        url,
        files={"file": (filename, video_bytes, "video/mp4")},
        data={"sensitivity": "medium", "tracker_backend": tracker},
    )
    client_total_ms = (perf_counter() - started) * 1000.0
    response.raise_for_status()
    payload = response.json()
    return {
        **payload["timing"],
        "client_total_ms": client_total_ms,
        "tracks_detected": payload["tracks_detected"],
        "people_analyzed": payload["people_analyzed"],
    }


def _summarize(runs: list[dict]) -> dict:
    timing_summary = {}
    for field in TIMING_FIELDS:
        values = [float(run[field]) for run in runs]
        timing_summary[field] = {
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    return {
        "runs": len(runs),
        "tracks_detected": [run["tracks_detected"] for run in runs],
        "people_analyzed": [run["people_analyzed"] for run in runs],
        "timing_ms": timing_summary,
    }


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.runs <= 0 or args.warmup < 0:
        raise ValueError("runs must be positive and warmup cannot be negative")

    video_bytes = args.input.read_bytes()
    report = {
        "input": str(args.input),
        "size_bytes": len(video_bytes),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "warmup": args.warmup,
        "runs": args.runs,
        "trackers": {},
    }
    with httpx.Client(timeout=args.timeout) as client:
        for tracker in args.trackers:
            for _ in range(args.warmup):
                _request(client, args.url, video_bytes, args.input.name, tracker)
            measured = [
                _request(client, args.url, video_bytes, args.input.name, tracker)
                for _ in range(args.runs)
            ]
            report["trackers"][tracker] = _summarize(measured)

    formatted = json.dumps(report, ensure_ascii=False, indent=2)
    print(formatted)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")

    if args.max_api_ms is not None:
        for tracker, summary in report["trackers"].items():
            mean_api_ms = summary["timing_ms"]["api_total_ms"]["mean"]
            if mean_api_ms > args.max_api_ms:
                raise RuntimeError(
                    f"{tracker} mean api_total_ms={mean_api_ms:.2f} exceeds {args.max_api_ms:.2f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
