"""Tests for ESS generation and simulated impulse-response measurement."""

import sys

import numpy as np
import pytest
from scipy import signal

from measure_ir import main as measure_ir_main
from src.deconv import crop_impulse_response, deconvolve
from src.simulation import simulate_recording
from src.sweep import generate_sweep


def test_sweep_inverse_pair_produces_a_sharp_loopback_peak() -> None:
    sample_rate = 16_000
    sweep, inverse = generate_sweep(
        sample_rate, 20, 7_000, duration=2.0, fade_duration=0.01
    )
    loopback = signal.fftconvolve(sweep, inverse, mode="full")

    peak_index = int(np.argmax(np.abs(loopback)))
    peak = float(np.abs(loopback[peak_index]))
    sidelobes = np.abs(loopback).copy()
    sidelobes[max(0, peak_index - 50) : peak_index + 51] = 0

    assert sweep[0] == 0
    assert sweep[-1] == 0
    assert inverse[0] == 0
    assert inverse[-1] == 0
    assert peak_index == sweep.size - 1
    assert peak == pytest.approx(1.0, abs=1e-12)
    assert np.max(sidelobes) < peak * 0.04


def test_simulated_measurement_recovers_one_khz_lowpass() -> None:
    sample_rate = 48_000
    sweep, inverse = generate_sweep(
        sample_rate, 20, 20_000, duration=2.0, fade_duration=0.01
    )
    recorded = simulate_recording(
        sweep,
        sample_rate,
        highpass_hz=None,
        lowpass_hz=1_000,
        noise_rms=1e-6,
        seed=17,
        tail_duration=0.25,
    )
    result = deconvolve(recorded, inverse, sweep)
    impulse_response = crop_impulse_response(
        result.impulse_response, sample_rate, duration=0.2
    )

    fft_size = 65_536
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)
    measured = 20 * np.log10(
        np.maximum(np.abs(np.fft.rfft(impulse_response, n=fft_size)), 1e-20)
    )
    reference_index = int(np.argmin(np.abs(frequencies - 200)))
    measured -= measured[reference_index]

    sos = signal.butter(4, 1_000, fs=sample_rate, output="sos")
    _, theoretical_response = signal.sosfreqz(sos, worN=frequencies, fs=sample_rate)
    theoretical = 20 * np.log10(np.maximum(np.abs(theoretical_response), 1e-20))
    theoretical -= theoretical[reference_index]
    comparison_band = (frequencies >= 100) & (frequencies <= 3_000)
    cutoff_index = int(np.argmin(np.abs(frequencies - 1_000)))

    assert (
        np.max(np.abs(measured[comparison_band] - theoretical[comparison_band])) < 0.5
    )
    assert measured[cutoff_index] == pytest.approx(-3.0103, abs=0.5)


def test_default_simulation_recovers_highpass_and_lowpass() -> None:
    sample_rate = 48_000
    sweep, inverse = generate_sweep(
        sample_rate, 20, 20_000, duration=2.0, fade_duration=0.01
    )
    recorded = simulate_recording(
        sweep,
        sample_rate,
        highpass_hz=100,
        lowpass_hz=5_000,
        noise_rms=1e-6,
        seed=9,
        tail_duration=0.25,
    )
    result = deconvolve(recorded, inverse, sweep)
    impulse_response = crop_impulse_response(
        result.impulse_response, sample_rate, duration=0.2
    )

    fft_size = 65_536
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)
    measured = 20 * np.log10(
        np.maximum(np.abs(np.fft.rfft(impulse_response, n=fft_size)), 1e-20)
    )
    reference_index = int(np.argmin(np.abs(frequencies - 1_000)))
    measured -= measured[reference_index]

    highpass = signal.butter(4, 100, btype="highpass", fs=sample_rate, output="sos")
    lowpass = signal.butter(4, 5_000, btype="lowpass", fs=sample_rate, output="sos")
    _, highpass_response = signal.sosfreqz(highpass, worN=frequencies, fs=sample_rate)
    _, lowpass_response = signal.sosfreqz(lowpass, worN=frequencies, fs=sample_rate)
    theoretical = 20 * np.log10(
        np.maximum(np.abs(highpass_response * lowpass_response), 1e-20)
    )
    theoretical -= theoretical[reference_index]
    comparison_band = (frequencies >= 200) & (frequencies <= 8_000)

    assert (
        np.max(np.abs(measured[comparison_band] - theoretical[comparison_band])) < 0.5
    )


def test_simulation_rejects_invalid_filter_band() -> None:
    sweep, _ = generate_sweep(48_000, 20, 20_000, duration=0.2, fade_duration=0.005)

    with pytest.raises(ValueError, match="lower than low-pass"):
        simulate_recording(sweep, 48_000, highpass_hz=5_000, lowpass_hz=100)


def test_simulate_cli_writes_ir_and_plot(tmp_path, monkeypatch) -> None:
    impulse_response = tmp_path / "simulated-ir.wav"
    plot = tmp_path / "measurement.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_ir.py",
            "--simulate",
            "--sweep-duration",
            "0.5",
            "--ir-duration",
            "0.05",
            "--out-ir",
            str(impulse_response),
            "--out-plot",
            str(plot),
        ],
    )

    measure_ir_main()

    assert impulse_response.exists()
    assert plot.exists()
