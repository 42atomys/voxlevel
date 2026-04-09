"""WAV file I/O: reading and writing 16-bit mono 16kHz PCM."""

import logging
import wave

import numpy as np

logger = logging.getLogger(__name__)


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


def float_to_int16(signal: np.ndarray) -> np.ndarray:
    """Convert a float64 signal (in [-1, 1]) to int16 PCM."""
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
