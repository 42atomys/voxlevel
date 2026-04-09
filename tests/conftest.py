import numpy as np
import pytest


@pytest.fixture
def silence_16k() -> np.ndarray:
    return np.zeros(16000, dtype=np.float64)


@pytest.fixture
def tone_16k() -> np.ndarray:
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float64)
    return 0.5 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture
def tmp_wav(tmp_path, tone_16k) -> str:
    from voxlevel.io import write_wav

    path = str(tmp_path / "test.wav")
    write_wav(path, tone_16k, 16000)
    return path


@pytest.fixture
def tmp_pcm(tmp_path, tone_16k) -> str:
    from voxlevel.io import write_pcm

    path = str(tmp_path / "test.pcm")
    write_pcm(path, tone_16k, 16000)
    return path
