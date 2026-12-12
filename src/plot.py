"""Measurement report plotting."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import next_fast_len


def create_measurement_plot(
    raw_deconvolution: np.ndarray,
    impulse_response: np.ndarray,
    sample_rate: int,
    output_path: Path,
    raw_peak_index: int,
    start_frequency: float = 20.0,
    end_frequency: float = 20_000.0,
) -> int:
    """Plot peak-centered deconvolution, extracted IR, peak window, and FFT response."""
    if raw_deconvolution.ndim != 1 or raw_deconvolution.size == 0:
        raise ValueError("Raw deconvolution must be a non-empty mono signal.")
    if impulse_response.ndim != 1 or impulse_response.size == 0:
        raise ValueError("Impulse response must be a non-empty mono signal.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than 0 Hz.")
    if not np.all(np.isfinite(raw_deconvolution)) or not np.all(
        np.isfinite(impulse_response)
    ):
        raise ValueError("Plot signals must contain only finite samples.")

    ir_peak_index = int(np.argmax(np.abs(impulse_response)))
    upper_frequency = min(end_frequency, sample_rate / 2)
    if start_frequency <= 0 or start_frequency >= upper_frequency:
        raise ValueError("Frequency plot range must be positive and below Nyquist.")

    fft_size = next_fast_len(max(8_192, 4 * impulse_response.size))
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)
    magnitude = np.abs(np.fft.rfft(impulse_response, n=fft_size))
    frequency_mask = (frequencies >= start_frequency) & (frequencies <= upper_frequency)
    reference = float(np.max(magnitude[frequency_mask]))
    if reference <= 0 or not np.isfinite(reference):
        raise ValueError("Impulse response has no measurable energy in the plot range.")
    magnitude_db = 20 * np.log10(
        np.maximum(magnitude / reference, np.finfo(np.float64).tiny)
    )

    raw_half_window = max(1, round(sample_rate * 0.05))
    raw_start = max(0, raw_peak_index - raw_half_window)
    raw_end = min(raw_deconvolution.size, raw_peak_index + raw_half_window + 1)
    raw_indices = np.arange(raw_start, raw_end)
    raw_time = (raw_indices - raw_peak_index) / sample_rate

    ir_time = np.arange(impulse_response.size) / sample_rate
    ir_half_window = max(1, round(sample_rate * 0.01))
    zoom_start = max(0, ir_peak_index - ir_half_window)
    zoom_end = min(impulse_response.size, ir_peak_index + ir_half_window + 1)

    figure = plt.figure(figsize=(12, 10), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, height_ratios=(1, 1, 1.4))
    raw_axis = figure.add_subplot(grid[0, :])
    ir_axis = figure.add_subplot(grid[1, 0])
    zoom_axis = figure.add_subplot(grid[1, 1])
    frequency_axis = figure.add_subplot(grid[2, :])

    raw_axis.plot(raw_time, raw_deconvolution[raw_start:raw_end], linewidth=0.8)
    raw_axis.axvline(0, color="tab:red", linestyle="--", label="Detected peak")
    raw_axis.set(
        title=f"Inverse-filter convolution (peak sample {raw_peak_index})",
        xlabel="Time relative to peak [s]",
        ylabel="Amplitude",
    )
    raw_axis.grid(True, alpha=0.3)
    raw_axis.legend()

    ir_axis.plot(ir_time, impulse_response, linewidth=0.8)
    ir_axis.axvline(
        ir_peak_index / sample_rate, color="tab:red", linestyle="--", label="IR peak"
    )
    ir_axis.axvspan(
        zoom_start / sample_rate,
        (zoom_end - 1) / sample_rate,
        color="tab:orange",
        alpha=0.2,
        label="Zoom window",
    )
    ir_axis.set(
        title="Extracted impulse response", xlabel="Time [s]", ylabel="Amplitude"
    )
    ir_axis.grid(True, alpha=0.3)
    ir_axis.legend()

    zoom_axis.plot(
        ir_time[zoom_start:zoom_end],
        impulse_response[zoom_start:zoom_end],
        linewidth=0.9,
    )
    zoom_axis.axvline(
        ir_peak_index / sample_rate, color="tab:red", linestyle="--", label="IR peak"
    )
    zoom_axis.set(
        title="Automatic peak window",
        xlabel="Time [s]",
        ylabel="Amplitude",
    )
    zoom_axis.grid(True, alpha=0.3)
    zoom_axis.legend()

    frequency_axis.semilogx(frequencies[frequency_mask], magnitude_db[frequency_mask])
    frequency_axis.axhline(-3, color="gray", linestyle="--", linewidth=0.8)
    frequency_axis.set(
        title="Relative frequency response (FFT of extracted IR)",
        xlabel="Frequency [Hz]",
        ylabel="Magnitude [dB]",
        xlim=(start_frequency, upper_frequency),
    )
    frequency_axis.grid(True, which="both", alpha=0.3)

    try:
        figure.savefig(output_path, dpi=150)
    except OSError as exc:
        raise ValueError(
            f"Could not write measurement plot '{output_path}': {exc}"
        ) from exc
    finally:
        plt.close(figure)
    return ir_peak_index
