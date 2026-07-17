from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import utils


PROFILE_ARGS: Dict[str, List[str]] = {
    "balanced": [
        "--event-threshold",
        "0.40",
        "--similarity-threshold",
        "0.96",
    ],
    "high-recall": [
        "--event-threshold",
        "0.30",
        "--min-post-frames",
        "14",
    ],
    "dedup": [
        "--similarity-threshold",
        "0.90",
        "--diversity-weight",
        "0.40",
        "--min-temporal-gap",
        "2",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convenience CLI for skeleton frame sampling (wrapper over utils.py)."
    )
    parser.add_argument("--env-file", default=".env", help="Path to .env")
    parser.add_argument(
        "--input",
        default="",
        help="Input path. If points to a .skeleton file -> single-file mode; if directory -> folder mode.",
    )
    parser.add_argument("--out-dir", default="", help="Override output folder")
    parser.add_argument(
        "--output-format",
        default="",
        choices=["", "skeleton", "npz", "both"],
        help="Override output format",
    )
    parser.add_argument("--default-label", default="", help="Override default label")
    parser.add_argument("--label-map-json", default="", help="Override label map JSON")
    parser.add_argument(
        "--profile",
        default="",
        choices=["", "balanced", "high-recall", "dedup"],
        help="Quick preset for common tuning profiles",
    )
    parser.add_argument(
        "--print-command",
        action="store_true",
        help="Print the underlying utils.py arguments before running",
    )
    return parser


def build_utils_argv(args: argparse.Namespace, passthrough: List[str]) -> List[str]:
    argv: List[str] = ["--env-file", args.env_file]

    raw_input = str(args.input).strip()
    if raw_input:
        input_path = Path(raw_input)
        if input_path.exists() and input_path.is_dir():
            argv.extend(["--sample-dir", str(input_path)])
        elif input_path.suffix.lower() == ".skeleton":
            argv.extend(["--input-file", str(input_path)])
        else:
            argv.extend(["--sample-dir", str(input_path)])

    if args.out_dir:
        argv.extend(["--out-dir", args.out_dir])
    if args.output_format:
        argv.extend(["--output-format", args.output_format])
    if args.default_label:
        argv.extend(["--default-label", args.default_label])
    if args.label_map_json:
        argv.extend(["--label-map-json", args.label_map_json])
    if args.profile:
        argv.extend(PROFILE_ARGS[args.profile])

    argv.extend(passthrough)
    return argv


def main() -> int:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()

    argv = build_utils_argv(args, passthrough)
    if args.print_command:
        print("python utils.py", " ".join(argv))

    return utils.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
