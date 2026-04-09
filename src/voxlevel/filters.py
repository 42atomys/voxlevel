"""Audio preprocessing filters: DC removal and high-pass filtering."""

import numpy as np


def remove_dc(signal: np.ndarray) -> np.ndarray:
    """Remove DC offset from signal."""
    return signal - np.mean(signal)


def highpass_filter(signal: np.ndarray, sample_rate: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Apply a high-pass filter by subtracting a low-pass filtered version.

    Uses a windowed sinc FIR low-pass filter, then subtracts it from the
    original to get high-pass. Fully vectorized with numpy.
    """
    if len(signal) < 3:
        return signal.copy()

    # Design a low-pass FIR filter
    fc = cutoff_hz / sample_rate
    # Filter length: ~3 cycles of the cutoff frequency, but never longer than signal
    n = max(int(3.0 / fc), 64)
    n = min(n, len(signal))
    if n % 2 == 0:
        n -= 1
    if n < 3:
        return signal.copy()

    half = n // 2
    t = np.arange(-half, half + 1)
    # Windowed sinc
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(t == 0, 2 * fc, np.sin(2 * np.pi * fc * t) / (np.pi * t))
    # Hamming window
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
    kernel = sinc * window
    kernel /= np.sum(kernel)

    # Low-pass via convolution with edge-padding to avoid boundary artifacts
    pad_len = n // 2
    padded = np.pad(signal, pad_len, mode="edge")
    low_passed_padded = np.convolve(padded, kernel, mode="same")
    low_passed = low_passed_padded[pad_len:-pad_len]
    return signal - low_passed
