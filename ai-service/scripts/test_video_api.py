import argparse
import json
from pathlib import Path

import httpx


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Upload one video clip to the Backend AI prediction API."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/api/v1/predictions/video",
    )
    parser.add_argument("--sensitivity", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--tracker", choices=["custom", "bytetrack"], default="bytetrack")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output-json", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)

    with args.input.open("rb") as video_file:
        response = httpx.post(
            args.url,
            files={"file": (args.input.name, video_file, "video/mp4")},
            data={
                "sensitivity": args.sensitivity,
                "tracker_backend": args.tracker,
            },
            timeout=args.timeout,
        )

    payload = response.json()
    formatted = json.dumps(payload, ensure_ascii=False, indent=2)
    print(formatted)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")
    response.raise_for_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
