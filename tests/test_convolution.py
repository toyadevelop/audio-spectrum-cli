"""Tests for synthetic impulse responses and convolution."""

import numpy as np
import pytest
from scipy.io import wavfile

from convolve_cli import convolve_audio, convolve_wav, normalize_peak
from generate_ir import generate_ir


@pytest.mark.parametrize("method", ["direct", "fft"])
def test_delta_ir_is_identity(method: str) -> None:
    audio = np.array([0.25, -0.5, 0.75, 0.0])
    delta = np.array([1.0, 0.0, 0.0])
    result = convolve_audio(audio, delta, method)

    if method == "direct":
        np.testing.assert_array_equal(result, audio)
    else:
        np.testing.assert_allclose(result, audio, rtol=0, atol=1e-15)


def test_direct_and_fft_convolution_agree() -> None:
    rng = np.random.default_rng(42)
    audio = rng.standard_normal((257, 2))
    ir = rng.standard_normal(53)

    direct = convolve_audio(audio, ir, "direct")
    fft = convolve_audio(audio, ir, "fft")

    assert direct.shape == (audio.shape[0] + ir.size - 1, 2)
    np.testing.assert_allclose(direct, fft, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_generated_ir_is_reproducible(noise_type: str) -> None:
    first = generate_ir(8_000, 0.2, 0.3, noise_type, seed=7)
    second = generate_ir(8_000, 0.2, 0.3, noise_type, seed=7)

    assert first.dtype == np.float32
    assert first.shape == (2_400,)
    np.testing.assert_array_equal(first, second)
    assert first[0] == 1


def test_peak_normalization_targets_minus_one_dbfs() -> None:
    normalized = normalize_peak(np.array([-0.5, 0.25]), -1.0)

    assert np.max(np.abs(normalized)) == pytest.approx(10 ** (-1 / 20))


def test_convolve_wav_rejects_mismatched_sample_rates(tmp_path) -> None:
    source = tmp_path / "input.wav"
    ir_path = tmp_path / "ir.wav"
    output = tmp_path / "output.wav"
    wavfile.write(source, 48_000, np.array([0.1, 0.2], dtype=np.float32))
    wavfile.write(ir_path, 44_100, np.array([1.0], dtype=np.float32))

    with pytest.raises(ValueError, match="sample rate"):
        convolve_wav(source, ir_path, output)

    assert not output.exists()


def test_convolve_wav_benchmarks_and_writes_normalized_stereo(tmp_path, capsys) -> None:
    source = tmp_path / "input.wav"
    ir_path = tmp_path / "ir.wav"
    output = tmp_path / "output.wav"
    audio = np.array([[0.8, -0.8], [0.4, 0.2]], dtype=np.float32)
    wavfile.write(source, 48_000, audio)
    wavfile.write(ir_path, 48_000, np.array([1.0, 0.5], dtype=np.float32))

    convolve_wav(source, ir_path, output, benchmark=True)
    stdout = capsys.readouterr().out
    rate, result = wavfile.read(output)

    assert "direct:" in stdout
    assert "fft:" in stdout
    assert "Max Absolute Error:" in stdout
    assert rate == 48_000
    assert result.dtype == np.float32
    assert result.shape == (3, 2)
    assert np.max(np.abs(result)) == pytest.approx(10 ** (-1 / 20), abs=1e-6)
