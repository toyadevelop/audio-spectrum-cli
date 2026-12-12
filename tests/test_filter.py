"""Tests for IIR filter design, frequency response, and WAV processing."""

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

from filter_cli import design_filter, filter_audio, filter_wav, frequency_response


def test_lowpass_response_has_expected_cutoff_and_stopband_attenuation() -> None:
    sample_rate = 48_000
    cutoff = 1_000
    sos = design_filter("lowpass", [cutoff], order=4, sample_rate=sample_rate)
    frequencies, magnitude_db, _ = frequency_response(sos, sample_rate)

    _, dc_response = signal.sosfreqz(sos, worN=[0], fs=sample_rate)
    dc_gain = 20 * np.log10(abs(dc_response[0]))
    cutoff_gain = np.interp(cutoff, frequencies, magnitude_db)
    stopband_gain = np.interp(4_000, frequencies, magnitude_db)
    digital_frequency_ratio = np.tan(np.pi * 4_000 / sample_rate) / np.tan(
        np.pi * cutoff / sample_rate
    )
    theoretical_stopband_gain = -10 * np.log10(
        1 + digital_frequency_ratio ** (2 * 4)
    )

    assert dc_gain == pytest.approx(0, abs=0.02)
    assert cutoff_gain == pytest.approx(-3.0103, abs=0.03)
    assert stopband_gain == pytest.approx(theoretical_stopband_gain, abs=0.2)


def test_lowpass_has_unity_dc_gain_and_reduces_high_frequency_tone() -> None:
    sample_rate = 48_000
    time = np.arange(sample_rate) / sample_rate
    audio = np.sin(2 * np.pi * 100 * time) + np.sin(2 * np.pi * 8_000 * time)
    sos = design_filter("lowpass", [1_000], order=4, sample_rate=sample_rate)
    filtered = filter_audio(audio, sos)

    assert np.mean(filter_audio(np.ones(sample_rate), sos)[-1_000:]) == pytest.approx(
        1, abs=1e-4
    )
    assert np.sqrt(np.mean(filtered[-12_000:] ** 2)) < 0.72


@pytest.mark.parametrize("cutoff", [[0], [24_000], [-1]])
def test_rejects_cutoff_outside_valid_range(cutoff: list[float]) -> None:
    with pytest.raises(ValueError, match="below Nyquist"):
        design_filter("lowpass", cutoff, sample_rate=48_000)


def test_biquad_q_changes_lowpass_response() -> None:
    low_q = design_filter("lowpass", [1_000], order=2, design="biquad", q=0.5)
    high_q = design_filter("lowpass", [1_000], order=2, design="biquad", q=2.0)

    assert not np.allclose(low_q, high_q)


def test_filter_wav_preserves_channels_and_prevents_clipping(tmp_path) -> None:
    sample_rate = 48_000
    time = np.arange(sample_rate) / sample_rate
    audio = np.column_stack(
        (0.9 * np.sin(2 * np.pi * 100 * time), 0.9 * np.sin(2 * np.pi * 200 * time))
    )
    source = tmp_path / "input.wav"
    destination = tmp_path / "filtered.wav"
    wavfile.write(source, sample_rate, np.round(audio * 32767).astype(np.int16))
    sos = design_filter("lowpass", [1_000], sample_rate=sample_rate)

    filter_wav(source, destination, sos, sample_rate)
    output_rate, filtered = wavfile.read(destination)

    assert output_rate == sample_rate
    assert filtered.shape == audio.shape
    assert filtered.dtype == np.int16
    assert np.max(np.abs(filtered.astype(np.int32))) <= np.iinfo(np.int16).max
