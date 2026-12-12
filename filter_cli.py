#!/usr/bin/env python3
"""Design an IIR filter, plot its Bode response, and optionally filter a WAV."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


def _validate_filter(
    filter_type: str,
    cutoff: Sequence[float],
    order: int,
    sample_rate: int,
    design: str,
    q: float | None,
) -> tuple[float, ...]:
    if filter_type not in ("lowpass", "highpass", "bandpass"):
        raise ValueError("Filter type must be lowpass, highpass, or bandpass.")
    if design not in ("butterworth", "biquad"):
        raise ValueError("Filter design must be butterworth or biquad.")
    if sample_rate <= 40:
        raise ValueError("Sample rate must be greater than 40 Hz.")
    if order < 1:
        raise ValueError("Filter order must be at least 1.")
    if design == "biquad" and order != 2:
        raise ValueError("Biquad filters require --order 2.")
    if design == "butterworth" and q is not None:
        raise ValueError("--q can only be used with --design biquad.")

    expected_cutoffs = 2 if filter_type == "bandpass" else 1
    if len(cutoff) != expected_cutoffs:
        if filter_type == "bandpass":
            raise ValueError("Bandpass filters require two cutoff frequencies.")
        raise ValueError(f"{filter_type} filters require one cutoff frequency.")
    normalized_cutoff = tuple(float(value) for value in cutoff)
    if not all(np.isfinite(value) for value in normalized_cutoff):
        raise ValueError("Cutoff frequencies must be finite numbers.")
    nyquist = sample_rate / 2
    if any(value <= 0 or value >= nyquist for value in normalized_cutoff):
        raise ValueError(
            f"Cutoff frequencies must be greater than 0 and below Nyquist "
            f"({nyquist:g} Hz)."
        )
    if filter_type == "bandpass" and normalized_cutoff[0] >= normalized_cutoff[1]:
        raise ValueError("Bandpass cutoffs must be in increasing order.")
    if q is not None and (not np.isfinite(q) or q <= 0):
        raise ValueError("Q must be a finite number greater than 0.")
    return normalized_cutoff


def _design_biquad(
    filter_type: str,
    cutoff: tuple[float, ...],
    sample_rate: int,
    q: float | None,
) -> np.ndarray:
    if filter_type == "bandpass":
        center = float(np.sqrt(cutoff[0] * cutoff[1]))
        quality = q if q is not None else center / (cutoff[1] - cutoff[0])
    else:
        center = cutoff[0]
        quality = q if q is not None else 1 / np.sqrt(2)

    omega = 2 * np.pi * center / sample_rate
    cosine = np.cos(omega)
    sine = np.sin(omega)
    alpha = sine / (2 * quality)

    if filter_type == "lowpass":
        numerator = [(1 - cosine) / 2, 1 - cosine, (1 - cosine) / 2]
    elif filter_type == "highpass":
        numerator = [(1 + cosine) / 2, -(1 + cosine), (1 + cosine) / 2]
    else:
        numerator = [sine / 2, 0, -sine / 2]
    denominator = [1 + alpha, -2 * cosine, 1 - alpha]
    return signal.tf2sos(numerator, denominator)


def design_filter(
    filter_type: str,
    cutoff: Sequence[float],
    order: int = 4,
    sample_rate: int = 48_000,
    design: str = "butterworth",
    q: float | None = None,
) -> np.ndarray:
    """Return a validated low-, high-, or band-pass filter in SOS form."""
    frequencies = _validate_filter(filter_type, cutoff, order, sample_rate, design, q)
    if design == "biquad":
        return _design_biquad(filter_type, frequencies, sample_rate, q)

    scipy_type = {"lowpass": "lowpass", "highpass": "highpass", "bandpass": "bandpass"}[
        filter_type
    ]
    return signal.butter(
        order,
        frequencies[0] if len(frequencies) == 1 else frequencies,
        btype=scipy_type,
        fs=sample_rate,
        output="sos",
    )


def frequency_response(
    sos: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate frequency, magnitude [dB], and unwrapped phase [degrees]."""
    upper_frequency = min(20_000.0, sample_rate / 2)
    if upper_frequency <= 20:
        raise ValueError("Sample rate must be greater than 40 Hz to plot the response.")
    frequencies = np.geomspace(20, upper_frequency, 4096)
    _, response = signal.sosfreqz(sos, worN=frequencies, fs=sample_rate)
    magnitude_db = 20 * np.log10(np.maximum(np.abs(response), np.finfo(float).tiny))
    phase_degrees = np.rad2deg(np.unwrap(np.angle(response)))
    return frequencies, magnitude_db, phase_degrees


def create_bode_plot(
    output: Path,
    sos: np.ndarray,
    sample_rate: int,
    cutoff: Sequence[float],
) -> None:
    frequencies, magnitude_db, phase_degrees = frequency_response(sos, sample_rate)
    figure, (magnitude_axis, phase_axis) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, constrained_layout=True
    )
    magnitude_axis.semilogx(frequencies, magnitude_db, linewidth=1)
    magnitude_axis.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    magnitude_axis.axhline(-3, color="gray", linestyle="--", linewidth=0.8)
    for frequency in cutoff:
        magnitude_axis.axvline(frequency, color="tab:red", linestyle=":", linewidth=0.9)
        phase_axis.axvline(frequency, color="tab:red", linestyle=":", linewidth=0.9)
    magnitude_axis.set(
        title="IIR filter frequency response",
        ylabel="Magnitude [dB]",
        xlim=(20, min(20_000, sample_rate / 2)),
    )
    magnitude_axis.grid(True, which="both", alpha=0.3)

    phase_axis.semilogx(frequencies, phase_degrees, linewidth=1)
    phase_axis.set(
        xlabel="Frequency [Hz]",
        ylabel="Phase [deg]",
        xlim=(20, min(20_000, sample_rate / 2)),
    )
    phase_axis.set_xticks(
        [
            tick
            for tick in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000, 20_000)
            if tick <= min(20_000, sample_rate / 2)
        ]
    )
    phase_axis.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    phase_axis.grid(True, which="both", alpha=0.3)

    try:
        figure.savefig(output, dpi=150)
    except OSError as exc:
        raise ValueError(f"Could not write plot '{output}': {exc}") from exc
    finally:
        plt.close(figure)


def _wav_to_float(data: np.ndarray) -> np.ndarray:
    if data.size == 0:
        raise ValueError("WAV file contains no audio samples.")
    if data.ndim not in (1, 2):
        raise ValueError("Only mono and multichannel WAV files are supported.")
    if np.issubdtype(data.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        return (data.astype(np.float64) - midpoint) / midpoint
    if np.issubdtype(data.dtype, np.signedinteger):
        limits = np.iinfo(data.dtype)
        scale = max(abs(limits.min), limits.max)
        return data.astype(np.float64) / scale
    if np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float64)
        if not np.all(np.isfinite(audio)):
            raise ValueError("WAV file contains non-finite audio samples.")
        return audio
    raise ValueError(f"Unsupported WAV sample format: {data.dtype}")


def filter_audio(audio: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Filter audio with SOS and scale down only if its peak would clip."""
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must contain samples in mono or multichannel form.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite samples.")
    initial_state = signal.sosfilt_zi(sos)
    initial_state = (
        initial_state.reshape(initial_state.shape + (1,) * (audio.ndim - 1)) * audio[0]
    )
    filtered, _ = signal.sosfilt(sos, audio, axis=0, zi=initial_state)
    if not np.all(np.isfinite(filtered)):
        raise ValueError("Filter produced non-finite audio samples.")
    peak = float(np.max(np.abs(filtered)))
    if peak > 1:
        filtered = filtered / peak
    return filtered


def _float_to_wav(audio: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.unsignedinteger):
        limits = np.iinfo(dtype)
        midpoint = (limits.max + 1) / 2
        values = np.rint(audio * midpoint + midpoint)
        return np.clip(values, limits.min, limits.max).astype(dtype)
    if np.issubdtype(dtype, np.signedinteger):
        limits = np.iinfo(dtype)
        scale = max(abs(limits.min), limits.max)
        values = np.rint(audio * scale)
        return np.clip(values, limits.min, limits.max).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return audio.astype(dtype)
    raise ValueError(f"Unsupported WAV sample format: {dtype}")


def filter_wav(
    input_path: Path, output_path: Path, sos: np.ndarray, sample_rate: int
) -> None:
    try:
        input_rate, data = wavfile.read(input_path)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(
            f"Could not read '{input_path}' as a valid WAV file: {exc}"
        ) from exc
    if input_rate != sample_rate:
        raise ValueError(
            f"WAV sample rate is {input_rate} Hz but --fs is {sample_rate} Hz; "
            "set --fs to match the input file."
        )
    audio = _wav_to_float(data)
    filtered = filter_audio(audio, sos)
    encoded = _float_to_wav(filtered, data.dtype)
    try:
        wavfile.write(output_path, sample_rate, encoded)
    except OSError as exc:
        raise ValueError(f"Could not write output WAV '{output_path}': {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Design an IIR filter, plot its Bode response, and optionally filter a WAV."
    )
    parser.add_argument(
        "--type",
        choices=("lowpass", "highpass", "bandpass"),
        required=True,
        help="Filter response type",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        nargs="+",
        required=True,
        help="One cutoff in Hz, or two increasing cutoffs for bandpass",
    )
    parser.add_argument(
        "--order", type=int, default=4, help="Filter order (default: 4)"
    )
    parser.add_argument(
        "--fs", type=int, default=48_000, help="Sample rate in Hz (default: 48000)"
    )
    parser.add_argument(
        "--design",
        choices=("butterworth", "biquad"),
        default="butterworth",
        help="Filter design (default: butterworth)",
    )
    parser.add_argument("--q", type=float, help="Biquad quality factor")
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("bode.png"),
        help="Bode plot path (default: bode.png)",
    )
    parser.add_argument("--input", type=Path, help="Optional input WAV file to filter")
    parser.add_argument("--out-wav", type=Path, help="Filtered output WAV path")
    args = parser.parse_args()

    if (args.input is None) != (args.out_wav is None):
        parser.error("--input and --out-wav must be specified together.")
    if (
        args.input is not None
        and args.out_wav is not None
        and args.input.resolve() == args.out_wav.resolve()
    ):
        parser.error("--out-wav must not overwrite the input WAV file.")

    try:
        sos = design_filter(
            args.type, args.cutoff, args.order, args.fs, args.design, args.q
        )
        create_bode_plot(args.plot, sos, args.fs, args.cutoff)
        if args.input is not None and args.out_wav is not None:
            filter_wav(args.input, args.out_wav, sos, args.fs)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Saved Bode plot to {args.plot}")
    if args.out_wav is not None:
        print(f"Saved filtered WAV to {args.out_wav}")


if __name__ == "__main__":
    main()
