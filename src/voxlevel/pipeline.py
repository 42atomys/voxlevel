"""Main processing pipeline: ties together filters, VAD, AGC, and limiter."""

import numpy as np

from voxlevel.agc import compute_gain_envelope
from voxlevel.filters import highpass_filter, remove_dc
from voxlevel.limiter import lookahead_limiter
from voxlevel.vad import detect_speech


def process(
    signal: np.ndarray,
    sample_rate: int,
    target_db: float = -6.0,
    max_gain_db: float = 30.0,
    highpass_cutoff_hz: float = 80.0,
    rms_window_ms: float = 400.0,
    smooth_window_ms: float = 200.0,
    lookahead_ms: float = 5.0,
    limiter_release_ms: float = 50.0,
) -> np.ndarray:
    """Run the full normalization pipeline on a float64 signal.

    Pipeline:
        1. DC removal
        2. High-pass filter (remove wind, handling noise, plosives)
        3. VAD detection (Silero-VAD ONNX)
        4. AGC: compute gain envelope targeting target_db RMS
        5. Apply gain envelope
        6. Lookahead limiter at target_db (prevents peaks from exceeding target)

    The AGC and limiter both target the same level. The AGC brings quiet
    speech up, and the limiter pulls loud peaks down. Together they compress
    the dynamic range so all speech sits close to target_db.

    Args:
        signal: 1D float64 audio signal in [-1, 1].
        sample_rate: Sample rate in Hz (8000 or 16000).
        target_db: Target output RMS level in dB (default: -6.0).
        max_gain_db: Maximum gain boost in dB (default: 30.0).
        highpass_cutoff_hz: High-pass filter cutoff frequency (default: 80.0).
        rms_window_ms: Sliding RMS window size in ms (default: 400.0).
        smooth_window_ms: Bidirectional gain smoothing window in ms (default: 200.0).
        lookahead_ms: Limiter lookahead duration in ms (default: 5.0).
        limiter_release_ms: Limiter release time constant in ms (default: 50.0).

    Returns:
        Processed float64 signal, same length as input.
    """
    if len(signal) == 0:
        return signal.copy()

    # Preprocessing
    signal = remove_dc(signal)
    signal = highpass_filter(signal, sample_rate, cutoff_hz=highpass_cutoff_hz)

    # VAD
    speech_mask = detect_speech(signal, sample_rate)

    # AGC
    gain_envelope = compute_gain_envelope(
        signal,
        sample_rate,
        speech_mask,
        target_db=target_db,
        max_gain_db=max_gain_db,
        rms_window_ms=rms_window_ms,
        smooth_window_ms=smooth_window_ms,
    )
    signal = signal * gain_envelope

    # Limiter (prevents peaks from exceeding target)
    signal = lookahead_limiter(
        signal,
        sample_rate,
        threshold_db=target_db,
        lookahead_ms=lookahead_ms,
        release_ms=limiter_release_ms,
    )

    return signal
