"""Shared test fixtures."""

import numpy as np
import pytest


@pytest.fixture
def silence_16k() -> np.ndarray:
    """1 second of silence at 16kHz."""
    return np.zeros(16000, dtype=np.float64)


@pytest.fixture
def tone_16k() -> np.ndarray:
    """1 second of 440Hz sine wave at 16kHz, amplitude 0.5."""
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float64)
    return 0.5 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture
def quiet_tone_16k() -> np.ndarray:
    """1 second of very quiet 440Hz tone at 16kHz, amplitude 0.001."""
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float64)
    return 0.001 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture
def loud_tone_16k() -> np.ndarray:
    """1 second of loud 440Hz tone at 16kHz, amplitude 0.95."""
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float64)
    return 0.95 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture
def tmp_wav(tmp_path, tone_16k) -> str:
    """Write a temporary WAV file and return its path."""
    from voxlevel.io import write_wav

    path = str(tmp_path / "test.wav")
    write_wav(path, tone_16k, 16000)
    return path
