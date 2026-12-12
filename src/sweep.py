"""Exponential sine sweep and inverse-filter generation."""

import numpy as np
from scipy import signal


def generate_sweep(
    sample_rate: int = 48_000,
    start_frequency: float = 20.0,
    end_frequency: float = 20_000.0,
    duration: float = 5.0,
    fade_duration: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a faded exponential sine sweep and its weighted inverse filter."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than 0 Hz.")
    if (
        not np.isfinite(start_frequency)
        or not np.isfinite(end_frequency)
        or start_frequency <= 0
        or end_frequency <= start_frequency
        or end_frequency >= sample_rate / 2
    ):
        raise ValueError("Frequencies must satisfy 0 < start < end < Nyquist.")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be a finite number greater than 0 seconds.")
    if not np.isfinite(fade_duration) or fade_duration <= 0:
        raise ValueError(
            "Fade duration must be a finite number greater than 0 seconds."
        )

    sample_count = round(sample_rate * duration)
    fade_samples = round(sample_rate * fade_duration)
    if sample_count < 2 or fade_samples < 2 or 2 * fade_samples > sample_count:
        raise ValueError("Duration must be long enough to contain both fades.")

    time = np.arange(sample_count, dtype=np.float64) / sample_rate
    log_frequency_ratio = np.log(end_frequency / start_frequency)
    sweep_rate = log_frequency_ratio / duration
    phase = 2 * np.pi * start_frequency / sweep_rate * np.expm1(sweep_rate * time)
    sweep = 0.8 * np.sin(phase)

    fade = np.sin(np.linspace(0, np.pi / 2, fade_samples))
    sweep[:fade_samples] *= fade
    sweep[-fade_samples:] *= fade[::-1]

    inverse_time = time
    inverse_frequency = end_frequency * np.exp(-sweep_rate * inverse_time)
    octaves_below_end = np.log2(end_frequency / inverse_frequency)
    amplitude_correction = 10 ** (-3 * octaves_below_end / 20)
    inverse = sweep[::-1] * amplitude_correction

    loopback = signal.fftconvolve(sweep, inverse, mode="full")
    loopback_peak = float(np.max(np.abs(loopback)))
    if not np.isfinite(loopback_peak) or loopback_peak == 0:
        raise ValueError("Could not normalize the inverse filter.")
    inverse /= loopback_peak
    return sweep, inverse
