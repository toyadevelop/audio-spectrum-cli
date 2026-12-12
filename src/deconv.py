"""Fast deconvolution and impulse-response windowing."""

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.fft import next_fast_len


@dataclass(frozen=True)
class DeconvolutionResult:
    """Raw inverse-filter convolution and calibrated impulse response."""

    raw: np.ndarray
    impulse_response: np.ndarray
    peak_index: int


def deconvolve(
    recorded: np.ndarray,
    inverse: np.ndarray,
    sweep: np.ndarray,
    regularization: float = 1e-12,
) -> DeconvolutionResult:
    """Extract a system response and compensate for the sweep/inverse pair."""
    for name, audio in (
        ("Recorded audio", recorded),
        ("Inverse filter", inverse),
        ("Sweep reference", sweep),
    ):
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError(f"{name} must be a non-empty mono signal.")
        if not np.all(np.isfinite(audio)):
            raise ValueError(f"{name} contains non-finite samples.")
    if inverse.size != sweep.size:
        raise ValueError(
            "Sweep and inverse filter must have the same number of samples."
        )
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("Regularization must be a finite value greater than 0.")

    raw = signal.fftconvolve(recorded, inverse, mode="full")
    calibration = signal.fftconvolve(sweep, inverse, mode="full")
    fft_size = next_fast_len(max(raw.size, calibration.size))
    raw_spectrum = np.fft.rfft(raw, n=fft_size)
    calibration_spectrum = np.fft.rfft(calibration, n=fft_size)
    calibration_power = np.abs(calibration_spectrum) ** 2
    maximum_power = float(np.max(calibration_power))
    if maximum_power == 0 or not np.isfinite(maximum_power):
        raise ValueError(
            "Sweep and inverse filter do not provide a usable calibration."
        )

    denominator = calibration_power + regularization * maximum_power
    response_spectrum = raw_spectrum * np.conj(calibration_spectrum) / denominator
    impulse_response = np.fft.irfft(response_spectrum, n=fft_size)
    if not np.all(np.isfinite(impulse_response)):
        raise ValueError("Deconvolution produced non-finite samples.")

    peak_index = int(np.argmax(np.abs(raw)))
    return DeconvolutionResult(raw, impulse_response, peak_index)


def crop_impulse_response(
    impulse_response: np.ndarray, sample_rate: int, duration: float
) -> np.ndarray:
    """Return the requested leading duration of an impulse response, zero-padded if needed."""
    if impulse_response.ndim != 1 or impulse_response.size == 0:
        raise ValueError("Impulse response must be a non-empty mono signal.")
    if not np.all(np.isfinite(impulse_response)):
        raise ValueError("Impulse response contains non-finite samples.")
    if sample_rate <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("Sample rate and impulse-response duration must be positive.")
    sample_count = round(sample_rate * duration)
    if sample_count < 1:
        raise ValueError("Impulse-response duration must produce at least one sample.")
    cropped = np.zeros(sample_count, dtype=np.float64)
    copied_samples = min(sample_count, impulse_response.size)
    cropped[:copied_samples] = impulse_response[:copied_samples]
    return cropped
