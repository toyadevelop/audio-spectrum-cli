#!/usr/bin/env python3
"""Generate a small, reproducible synthetic room impulse response WAV."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def _pink_noise(sample_count: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(sample_count))
    frequencies = np.fft.rfftfreq(sample_count)
    spectrum[1:] /= np.sqrt(frequencies[1:])
    noise = np.fft.irfft(spectrum, n=sample_count)
    noise -= np.mean(noise)
    peak = float(np.sqrt(np.mean(noise**2)))
    return noise / peak


def generate_ir(
    sample_rate: int = 48_000,
    rt60: float = 0.8,
    duration: float = 1.2,
    noise_type: str = "white",
    seed: int = 0,
) -> np.ndarray:
    """Create a mono RIR with a direct impulse, early reflections, and a decay tail."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than 0 Hz.")
    if not np.isfinite(rt60) or rt60 <= 0:
        raise ValueError("RT60 must be a finite number greater than 0 seconds.")
    if not np.isfinite(duration) or duration < rt60:
        raise ValueError("Duration must be finite and at least as long as RT60.")
    if noise_type not in ("white", "pink"):
        raise ValueError("Noise type must be white or pink.")

    sample_count = round(sample_rate * duration)
    if sample_count < 1:
        raise ValueError("Duration must produce at least one sample.")
    rng = np.random.default_rng(seed)
    ir = np.zeros(sample_count, dtype=np.float64)
    ir[0] = 1.0
    for delay, amplitude in (
        (0.011, 0.55),
        (0.017, 0.35),
        (0.029, 0.22),
        (0.043, 0.16),
    ):
        reflection_index = round(delay * sample_rate)
        if reflection_index < sample_count:
            ir[reflection_index] += amplitude

    tail_start = min(round(0.05 * sample_rate), sample_count)
    tail_length = sample_count - tail_start
    if tail_length:
        if noise_type == "pink":
            noise = _pink_noise(tail_length, rng)
        else:
            noise = rng.standard_normal(tail_length)
            noise /= np.sqrt(np.mean(noise**2))
        elapsed = np.arange(tail_length, dtype=np.float64) / sample_rate
        envelope = np.exp(-np.log(1000) * elapsed / rt60)
        ir[tail_start:] += 0.1 * noise * envelope

    return ir.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic room impulse response WAV."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("room_ir.wav"),
        help="Output WAV path (default: room_ir.wav)",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=48_000, help="Sample rate in Hz"
    )
    parser.add_argument(
        "--rt60", type=float, default=0.8, help="Reverberation time in seconds"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.2,
        help="IR duration in seconds (must be at least RT60)",
    )
    parser.add_argument(
        "--noise",
        choices=("white", "pink"),
        default="white",
        help="Reverberation-tail noise color (default: white)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    args = parser.parse_args()

    try:
        ir = generate_ir(
            args.sample_rate, args.rt60, args.duration, args.noise, args.seed
        )
        wavfile.write(args.output, args.sample_rate, ir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Saved {args.sample_rate} Hz synthetic RIR to {args.output}")


if __name__ == "__main__":
    main()
