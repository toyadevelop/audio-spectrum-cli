"""WAV input and float WAV output helpers."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def wav_to_float(data: np.ndarray) -> np.ndarray:
    """Convert supported WAV samples to finite float64 audio."""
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


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    """Read a WAV file and convert its samples to float64."""
    try:
        sample_rate, data = wavfile.read(path)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f"Could not read '{path}' as a valid WAV file: {exc}") from exc
    try:
        audio = wav_to_float(data)
    except ValueError as exc:
        raise ValueError(f"Could not read '{path}' as a valid WAV file: {exc}") from exc
    return sample_rate, audio


def write_float_wav(path: Path, sample_rate: int, audio: np.ndarray) -> None:
    """Write mono or multichannel audio as a floating-point WAV."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than 0 Hz.")
    if audio.ndim not in (1, 2) or audio.size == 0:
        raise ValueError("Audio must contain samples in mono or multichannel form.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite samples.")
    try:
        wavfile.write(path, sample_rate, audio.astype(np.float32))
    except OSError as exc:
        raise ValueError(f"Could not write output WAV '{path}': {exc}") from exc
