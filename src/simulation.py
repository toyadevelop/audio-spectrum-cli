"""Synthetic loudspeaker/filter recording for measurement validation."""

import numpy as np
from scipy import signal


def simulate_recording(
    sweep: np.ndarray,
    sample_rate: int,
    highpass_hz: float | None = 100.0,
    lowpass_hz: float | None = 5_000.0,
    noise_rms: float = 1e-6,
    seed: int = 0,
    tail_duration: float = 0.5,
) -> np.ndarray:
    """Pass a sweep through optional IIR filters and add reproducible white noise."""
    if sweep.ndim != 1 or sweep.size == 0 or not np.all(np.isfinite(sweep)):
        raise ValueError("Sweep must be a non-empty finite mono signal.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than 0 Hz.")
    if not np.isfinite(noise_rms) or noise_rms < 0:
        raise ValueError("Noise RMS must be a finite value greater than or equal to 0.")
    if not np.isfinite(tail_duration) or tail_duration < 0:
        raise ValueError("Tail duration must be finite and greater than or equal to 0.")
    if highpass_hz is not None and (
        not np.isfinite(highpass_hz)
        or highpass_hz <= 0
        or highpass_hz >= sample_rate / 2
    ):
        raise ValueError(
            "High-pass frequency must be greater than 0 and below Nyquist."
        )
    if lowpass_hz is not None and (
        not np.isfinite(lowpass_hz) or lowpass_hz <= 0 or lowpass_hz >= sample_rate / 2
    ):
        raise ValueError("Low-pass frequency must be greater than 0 and below Nyquist.")
    if highpass_hz is not None and lowpass_hz is not None and highpass_hz >= lowpass_hz:
        raise ValueError("High-pass frequency must be lower than low-pass frequency.")

    sections = []
    if highpass_hz is not None:
        sections.append(
            signal.butter(
                4, highpass_hz, btype="highpass", fs=sample_rate, output="sos"
            )
        )
    if lowpass_hz is not None:
        sections.append(
            signal.butter(4, lowpass_hz, btype="lowpass", fs=sample_rate, output="sos")
        )
    recorded = np.pad(sweep, (0, round(sample_rate * tail_duration)), mode="constant")
    if sections:
        recorded = signal.sosfilt(np.vstack(sections), recorded)
    if noise_rms:
        rng = np.random.default_rng(seed)
        recorded += rng.normal(0, noise_rms, size=recorded.size)
    return recorded
