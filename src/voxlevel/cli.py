"""CLI entry point for voxlevel."""

import argparse
import glob
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voxlevel",
        description="Normalize WAV voice recordings to a consistent target dB level.",
    )
    parser.add_argument(
        "input",
        nargs="+",
        help="Input WAV file(s). Supports glob patterns.",
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output file path (single file) or directory (multiple files).",
    )
    parser.add_argument(
        "--target-db",
        type=float,
        default=-6.0,
        help="Target output level in dB (default: -6.0).",
    )
    parser.add_argument(
        "--max-gain-db",
        type=float,
        default=30.0,
        help="Maximum gain boost in dB (default: 30.0).",
    )
    args = parser.parse_args()

    # Expand globs
    input_files: list[str] = []
    for pattern in args.input:
        expanded = glob.glob(pattern)
        if not expanded:
            print(f"Warning: no files matched '{pattern}'", file=sys.stderr)
        input_files.extend(sorted(expanded))

    if not input_files:
        print("Error: no input files found.", file=sys.stderr)
        sys.exit(1)

    # Determine output mode
    multiple = len(input_files) > 1
    if multiple and not os.path.isdir(args.output):
        os.makedirs(args.output, exist_ok=True)

    from voxlevel import normalize

    for filepath in input_files:
        if multiple:
            out_path = os.path.join(args.output, os.path.basename(filepath))
        else:
            out_path = args.output

        print(f"Processing: {filepath} -> {out_path}")
        normalize(filepath, output=out_path, target_db=args.target_db, max_gain_db=args.max_gain_db)

    print(f"Done. Processed {len(input_files)} file(s).")


if __name__ == "__main__":
    main()
