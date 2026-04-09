"""Automatic Gain Control: compute a continuous gain envelope to maintain constant output level."""

import numpy as np


def compute_rms_envelope(
    signal: np.ndarray,
    sample_rate: int,
    window_ms: float = 400.0,
) -> np.ndarray:
    """Compute a sliding RMS envelope over the signal.

    Uses a cumulative sum trick for O(n) computation regardless of window size.
    Returns RMS value per sample (same length as signal).
    """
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

    1. Compute sliding RMS of the signal
    2. Convert to dB, compute required gain at each sample
    3. Only update gain where speech is detected (VAD mask)
    4. Interpolate gain across silence gaps
    5. Bidirectional smoothing (non-causal) for artifact-free transitions
    """
    target_linear = 10.0 ** (target_db / 20.0)
    max_gain_linear = 10.0 ** (max_gain_db / 20.0)

    rms = compute_rms_envelope(signal, sample_rate, rms_window_ms)

    # Compute desired gain at each sample
    # Avoid division by zero: where RMS is near-zero, use max gain
    min_rms = 1e-10
    safe_rms = np.maximum(rms, min_rms)
    raw_gain = np.where(
        rms > min_rms,
        target_linear / safe_rms,
        max_gain_linear,
    )

    # Cap gain
    raw_gain = np.clip(raw_gain, 0.0, max_gain_linear)

    # Only trust gain values where speech is detected
    # For silence regions, interpolate between surrounding speech gains
    gain = _interpolate_silence(raw_gain, speech_mask)

    # Bidirectional smoothing for seamless transitions
    gain = _smooth_bidirectional(gain, sample_rate, smooth_window_ms)

    return gain


def _interpolate_silence(gain: np.ndarray, speech_mask: np.ndarray) -> np.ndarray:
    """Replace gain values in silence regions by interpolating from neighboring speech regions.

    If silence is at the start or end of the file, hold the nearest speech gain.
    """
    result = gain.copy()

    # Find speech region boundaries
    speech_indices = np.where(speech_mask)[0]
    if len(speech_indices) == 0:
        # No speech detected at all: return unity gain (don't amplify pure noise)
        return np.ones_like(gain)

    # For each silence region, linearly interpolate between the gain at the
    # last speech sample before it and the first speech sample after it
    silence_mask = ~speech_mask
    silence_indices = np.where(silence_mask)[0]

    if len(silence_indices) == 0:
        return result

    # Find nearest speech sample before and after each silence sample
    first_speech = speech_indices[0]
    last_speech = speech_indices[-1]

    # Leading silence: hold first speech gain
    result[:first_speech] = gain[first_speech]

    # Trailing silence: hold last speech gain
    result[last_speech + 1:] = gain[last_speech]

    # Interior silence gaps: interpolate
    # Find gap boundaries by looking at transitions in speech_mask
    diff = np.diff(speech_mask.astype(np.int8))
    # speech->silence transitions
    gap_starts = np.where(diff == -1)[0] + 1
    # silence->speech transitions
    gap_ends = np.where(diff == 1)[0] + 1

    # Only pair interior gaps: gap_starts that come after first_speech
    # and gap_ends that come before last_speech
    for gs in gap_starts:
        if gs <= first_speech or gs > last_speech:
            continue
        # Find the next gap_end after this gap_start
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


def _smooth_bidirectional(
    gain: np.ndarray,
    sample_rate: int,
    window_ms: float,
) -> np.ndarray:
    """Apply bidirectional (non-causal) smoothing using a moving average.

    Forward pass + backward pass averaged together eliminates any phase delay,
    giving perfectly symmetric smoothing.
    """
    window_samples = max(1, int(sample_rate * window_ms / 1000.0))

    kernel = np.ones(window_samples) / window_samples

    # Pad to avoid edge artifacts
    pad = window_samples
    padded = np.pad(gain, pad, mode="edge")

    # Forward pass
    forward = np.convolve(padded, kernel, mode="same")
    # Backward pass
    backward = np.convolve(padded[::-1], kernel, mode="same")[::-1]

    # Average both passes
    smoothed = (forward + backward) / 2.0

    return smoothed[pad:-pad]
