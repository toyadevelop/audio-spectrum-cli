#!/usr/bin/env python3
"""Convolve a dry WAV with an impulse response and compare direct/FFT methods."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal
from scipy.io import wavfile


def _wav_to_float(data: np.ndarray) -> np.ndarray:
    if data.size == 0:
        raise ValueError("WAV file contains no audio samples.")
    if data.ndim not in (1, 2):
        raise ValueError("Only mono and multichannel WAV files are supported.")
    if np.issubdtype(data.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        audio = (data.astype(np.float64) - midpoint) / midpoint
    elif np.issubdtype(data.dtype, np.signedinteger):
        limits = np.iinfo(data.dtype)
        scale = max(abs(limits.min), limits.max)
        audio = data.astype(np.float64) / scale
    elif np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV sample format: {data.dtype}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("WAV file contains non-finite audio samples.")
    return audio


def convolve_audio(
    audio: np.ndarray, ir: np.ndarray, method: str = "fft"
) -> np.ndarray:
    """Convolve mono or multichannel audio with a mono IR along the sample axis."""
    if method not in ("direct", "fft"):
        raise ValueError("Method must be direct or fft.")
    if audio.ndim not in (1, 2) or audio.shape[0] == 0:
        raise ValueError("Audio must contain samples in mono or multichannel form.")
    if ir.ndim != 1 or ir.size == 0:
        raise ValueError("Impulse response must be a non-empty mono signal.")
    if not np.all(np.isfinite(audio)) or not np.all(np.isfinite(ir)):
        raise ValueError("Audio and impulse response must contain only finite samples.")
    nonzero_samples = np.flatnonzero(ir)
    if nonzero_samples.size:
        ir = ir[: nonzero_samples[-1] + 1]
    else:
        ir = ir[:1]

    convolve = signal.convolve if method == "direct" else signal.fftconvolve
    if audio.ndim == 1:
        result = convolve(audio, ir, mode="full")
    else:
        result = np.column_stack(
            [convolve(audio[:, channel], ir, mode="full") for channel in range(audio.shape[1])]
        )
    if not np.all(np.isfinite(result)):
        raise ValueError("Convolution produced non-finite audio samples.")
    return result


def normalize_peak(audio: np.ndarray, target_peak_dbfs: float = -1.0) -> np.ndarray:
    """Scale non-silent audio so its peak equals the requested dBFS level."""
    if not np.isfinite(target_peak_dbfs) or target_peak_dbfs > 0:
        raise ValueError("Target peak must be a finite value at or below 0 dBFS.")
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("Audio must contain finite samples.")
    peak = float(np.max(np.abs(audio)))
    if peak == 0:
        return audio.copy()
    target_peak = 10 ** (target_peak_dbfs / 20)
    return audio * (target_peak / peak)


def _read_wav(path: Path) -> tuple[int, np.ndarray]:
    try:
        sample_rate, data = wavfile.read(path)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f"Could not read '{path}' as a valid WAV file: {exc}") from exc
    return sample_rate, _wav_to_float(data)


def convolve_wav(
    input_path: Path,
    ir_path: Path,
    output_path: Path,
    method: str = "fft",
    target_peak_dbfs: float = -1.0,
    benchmark: bool = False,
) -> tuple[float, float | None]:
    """Read WAV files, convolve them, normalize, and save float32 WAV output."""
    sample_rate, audio = _read_wav(input_path)
    ir_rate, ir = _read_wav(ir_path)
    if sample_rate != ir_rate:
        raise ValueError(
            f"Input sample rate is {sample_rate} Hz but IR sample rate is {ir_rate} Hz; "
            "resample one file so both rates match."
        )
    if ir.ndim != 1:
        raise ValueError("Impulse response WAV must be mono.")

    direct_result: np.ndarray | None = None
    fft_result: np.ndarray | None = None
    if benchmark:
        start = perf_counter()
        direct_result = convolve_audio(audio, ir, "direct")
        direct_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        fft_result = convolve_audio(audio, ir, "fft")
        fft_ms = (perf_counter() - start) * 1000
        max_error = float(np.max(np.abs(direct_result - fft_result)))
        print(f"direct: {direct_ms:.3f} ms")
        print(f"fft: {fft_ms:.3f} ms")
        print(f"Max Absolute Error: {max_error:.9g}")

    if method == "direct":
        convolved = direct_result if direct_result is not None else convolve_audio(audio, ir, method)
    elif method == "fft":
        convolved = fft_result if fft_result is not None else convolve_audio(audio, ir, method)
    else:
        raise ValueError("Method must be direct or fft.")
    normalized = normalize_peak(convolved, target_peak_dbfs)
    try:
        wavfile.write(output_path, sample_rate, normalized.astype(np.float32))
    except OSError as exc:
        raise ValueError(f"Could not write output WAV '{output_path}': {exc}") from exc
    return float(np.max(np.abs(normalized))), max_error if benchmark else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convolve a dry WAV with a mono impulse response."
    )
    parser.add_argument("--input", type=Path, required=True, help="Dry input WAV")
    parser.add_argument("--ir", type=Path, required=True, help="Mono impulse response WAV")
    parser.add_argument("--output", type=Path, required=True, help="Convolved output WAV")
    parser.add_argument(
        "--method",
        choices=("direct", "fft"),
        default="fft",
        help="Convolution method (default: fft)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run both methods and print their timings and maximum absolute error",
    )
    parser.add_argument(
        "--target-peak-dbfs",
        type=float,
        default=-1.0,
        help="Normalize output peak to this level (default: -1 dBFS; must be <= 0)",
    )
    args = parser.parse_args()

    if args.output.resolve() in (args.input.resolve(), args.ir.resolve()):
        parser.error("--output must not overwrite the input WAV or IR.")
    try:
        convolve_wav(
            args.input,
            args.ir,
            args.output,
            args.method,
            args.target_peak_dbfs,
            args.benchmark,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Saved convolved WAV to {args.output}")


if __name__ == "__main__":
    main()
