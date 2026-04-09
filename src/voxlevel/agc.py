import numpy as np


def compute_rms_envelope(
    signal: np.ndarray,
    sample_rate: int,
    window_ms: float = 400.0,
) -> np.ndarray:
    """Compute a sliding RMS envelope over the signal using a cumulative sum trick (O(n))."""
    if len(signal) == 0:
        return np.array([], dtype=np.float64)

    window_samples = max(1, int(sample_rate * window_ms / 1000.0))
    half_window = window_samples // 2

    squared = signal.astype(np.float64) ** 2
    cumsum = np.cumsum(squared)
    cumsum = np.insert(cumsum, 0, 0.0)

    n = len(signal)
    indices = np.arange(n)
    left = np.maximum(0, indices - half_window)
    right = np.minimum(n, indices + half_window)
    window_len = right - left
    rms = np.sqrt((cumsum[right] - cumsum[left]) / window_len)

    return rms


def compute_gain_envelope(
    signal: np.ndarray,
    sample_rate: int,
    speech_mask: np.ndarray,
    target_db: float = -6.0,
    max_gain_db: float = 30.0,
    rms_window_ms: float = 400.0,
    smooth_window_ms: float = 200.0,
) -> np.ndarray:
    """Compute the gain envelope that brings speech to target_db.

    Steps: sliding RMS -> per-sample gain -> silence interpolation -> smoothing.
    """
    target_linear = 10.0 ** (target_db / 20.0)
    max_gain_linear = 10.0 ** (max_gain_db / 20.0)

    rms = compute_rms_envelope(signal, sample_rate, rms_window_ms)

    min_rms = 1e-10
    safe_rms = np.maximum(rms, min_rms)
    raw_gain = np.where(
        rms > min_rms,
        target_linear / safe_rms,
        max_gain_linear,
    )
    raw_gain = np.clip(raw_gain, 0.0, max_gain_linear)

    gain = _interpolate_silence(raw_gain, speech_mask)
    gain = _smooth(gain, sample_rate, smooth_window_ms)

    return gain


def _interpolate_silence(gain: np.ndarray, speech_mask: np.ndarray) -> np.ndarray:
    """Replace gain in silence regions by interpolating from neighboring speech."""
    result = gain.copy()

    speech_indices = np.where(speech_mask)[0]
    if len(speech_indices) == 0:
        return np.ones_like(gain)

    silence_indices = np.where(~speech_mask)[0]
    if len(silence_indices) == 0:
        return result

    first_speech = speech_indices[0]
    last_speech = speech_indices[-1]

    # Leading/trailing silence: hold nearest speech gain
    result[:first_speech] = gain[first_speech]
    result[last_speech + 1:] = gain[last_speech]

    # Interior gaps: linear interpolation
    diff = np.diff(speech_mask.astype(np.int8))
    gap_starts = np.where(diff == -1)[0] + 1
    gap_ends = np.where(diff == 1)[0] + 1

    for gs in gap_starts:
        if gs <= first_speech or gs > last_speech:
            continue
        candidates = gap_ends[gap_ends > gs]
        if len(candidates) == 0:
            continue
        ge = candidates[0]
        if ge > last_speech:
            continue
        left_gain = gain[gs - 1]
        right_gain = gain[ge]
        length = ge - gs
        if length > 0:
            t = np.linspace(0.0, 1.0, length)
            result[gs:ge] = left_gain + t * (right_gain - left_gain)

    return result


def _smooth(
    gain: np.ndarray,
    sample_rate: int,
    window_ms: float,
) -> np.ndarray:
    """Zero-phase moving average. Symmetric boxcar = no phase delay in one pass."""
    window_samples = max(1, int(sample_rate * window_ms / 1000.0))

    kernel = np.ones(window_samples) / window_samples

    pad = window_samples
    padded = np.pad(gain, pad, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="same")

    return smoothed[pad:-pad]
