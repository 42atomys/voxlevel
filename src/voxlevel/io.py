import logging
import os
import wave
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

AudioFormat = Literal["wav", "pcm"]


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit mono WAV file and return (float64 signal in [-1, 1], sample_rate)."""
    with wave.open(path, "r") as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"Expected mono, got {wf.getnchannels()} channels")
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit, got {wf.getsampwidth() * 8}-bit")

        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    samples /= 32768.0

    return samples, sample_rate


def write_wav(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """Write a float64 signal (in [-1, 1]) to a 16-bit mono WAV file."""
    int16_data = float_to_int16(signal)

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())


def read_pcm(path: str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Read a headerless 16-bit mono little-endian PCM file.

    PCM carries no metadata, so the caller must supply sample_rate.
    Returns (float64 signal in [-1, 1], sample_rate) to match read_wav's contract.
    """
    file_size = os.path.getsize(path)
    if file_size == 0:
        raise ValueError(f"PCM file is empty: {path}")
    if file_size % 2 != 0:
        raise ValueError(
            f"PCM file has odd byte count ({file_size}), not valid 16-bit PCM: {path}"
        )
    raw = np.fromfile(path, dtype="<i2")
    samples = raw.astype(np.float64) / 32768.0
    return samples, sample_rate


def write_pcm(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """Write a float64 signal as headerless 16-bit mono little-endian PCM.

    sample_rate is accepted for API symmetry with write_wav but is not
    written -- PCM files have no header.
    """
    float_to_int16(signal).astype("<i2").tofile(path)


def detect_format(path: str) -> AudioFormat:
    """Determine audio format from file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        return "wav"
    if ext == ".pcm":
        return "pcm"
    raise ValueError(f"Unsupported audio format '{ext}': expected .wav or .pcm")


def read_audio(path: str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Read a WAV or PCM audio file, dispatching on file extension.

    sample_rate is only used for PCM files (WAV reads it from the header).
    """
    fmt = detect_format(path)
    if fmt == "pcm":
        return read_pcm(path, sample_rate)
    return read_wav(path)


def write_audio(path: str, signal: np.ndarray, sample_rate: int) -> None:
    """Write a float64 signal to a WAV or PCM file, dispatching on file extension."""
    fmt = detect_format(path)
    if fmt == "pcm":
        write_pcm(path, signal, sample_rate)
    else:
        write_wav(path, signal, sample_rate)


def float_to_int16(signal: np.ndarray) -> np.ndarray:
    if len(signal) == 0:
        return np.array([], dtype=np.int16)
    peak = float(np.max(np.abs(signal)))
    if peak > 1.0:
        logger.warning(
            "Signal peak %.3f exceeds 1.0 and will be clipped. "
            "Consider lowering target_db.",
            peak,
        )
    clipped = np.clip(signal, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)
