#!/usr/bin/env python3
"""Generate an exponential sine sweep and its inverse filter."""

import argparse
from pathlib import Path

from src.audio import write_float_wav
from src.sweep import generate_sweep


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a faded exponential sine sweep and matching inverse filter."
    )
    parser.add_argument("--sweep", type=Path, default=Path("sweep.wav"))
    parser.add_argument("--inverse", type=Path, default=Path("inverse.wav"))
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--start-frequency", type=float, default=20.0)
    parser.add_argument("--end-frequency", type=float, default=20_000.0)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--fade-duration", type=float, default=0.01)
    args = parser.parse_args()

    if args.sweep.resolve() == args.inverse.resolve():
        parser.error("--sweep and --inverse must be different files.")
    try:
        sweep, inverse = generate_sweep(
            args.sample_rate,
            args.start_frequency,
            args.end_frequency,
            args.duration,
            args.fade_duration,
        )
        write_float_wav(args.sweep, args.sample_rate, sweep)
        write_float_wav(args.inverse, args.sample_rate, inverse)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved {args.sample_rate} Hz sweep to {args.sweep}")
    print(f"Saved inverse filter to {args.inverse}")


if __name__ == "__main__":
    main()
