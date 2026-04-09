"""Lookahead brick-wall limiter to prevent clipping."""

import numpy as np


def lookahead_limiter(
    signal: np.ndarray,
    sample_rate: int,
    threshold_db: float = -6.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 50.0,
) -> np.ndarray:
    """Apply a lookahead limiter that prevents the signal from exceeding threshold_db.

    The lookahead allows the limiter to start reducing gain before the peak
    arrives, producing smoother gain reduction and less distortion than a
    sample-by-sample clipper.
    """
    if len(signal) == 0:
        return signal.copy()

    threshold_linear = 10.0 ** (threshold_db / 20.0)
    lookahead_samples = int(sample_rate * lookahead_ms / 1000.0)
    release_coeff = np.exp(-1.0 / (sample_rate * release_ms / 1000.0))

    abs_signal = np.abs(signal)

    # Vectorized gain reduction computation
    gain_reduction = np.where(
        abs_signal > threshold_linear,
        threshold_linear / np.maximum(abs_signal, 1e-10),
        1.0,
    )

    # Lookahead: use a minimum filter over a forward window
    # This propagates gain reduction backward so limiting starts early
    from numpy.lib.stride_tricks import sliding_window_view

    if lookahead_samples > 1 and lookahead_samples < len(gain_reduction):
        padded = np.pad(gain_reduction, (0, lookahead_samples), mode="edge")
        windows = sliding_window_view(padded, lookahead_samples + 1)
        gain_reduction = np.min(windows[: len(gain_reduction)], axis=1)

    # No limiting needed: skip the release smoothing entirely
    if np.all(gain_reduction >= 1.0 - 1e-10):
        return signal.copy()

    # Smooth the gain reduction: attack is instant, release is exponential.
    # Equivalent to: y[n] = min(x[n], alpha * y[n-1] + (1-alpha) * x[n])
    smoothed = _smooth_release(gain_reduction, release_coeff)

    return signal * smoothed


def _smooth_release(gain_reduction: np.ndarray, release_coeff: float) -> np.ndarray:
    """Apply instant-attack, exponential-release envelope smoothing.

    Uses scipy.signal.lfilter (C-speed) when available with an iterative
    fixed-point approach. Falls back to a Python loop otherwise.
    """
    try:
        return _smooth_release_lfilter(gain_reduction, release_coeff)
    except ImportError:
        return _smooth_release_loop(gain_reduction, release_coeff)


def _smooth_release_lfilter(gain_reduction: np.ndarray, release_coeff: float) -> np.ndarray:
    """Vectorized release smoothing using scipy.signal.lfilter.

    The instant-attack + exponential-release envelope is computed via
    iterative fixed-point: apply the release IIR filter, then enforce
    the attack constraint with np.minimum. Converges in 2-3 passes.
    """
    from scipy.signal import lfilter, lfilter_zi

    b = np.array([1.0 - release_coeff])
    a = np.array([1.0, -release_coeff])
    zi = lfilter_zi(b, a) * gain_reduction[0]

    envelope = gain_reduction.copy()
    for _ in range(3):
        filtered, _ = lfilter(b, a, envelope, zi=zi)
        new_envelope = np.minimum(gain_reduction, filtered)
        if np.allclose(new_envelope, envelope, atol=1e-8):
            return new_envelope
        envelope = new_envelope

    return envelope


def _smooth_release_loop(gain_reduction: np.ndarray, release_coeff: float) -> np.ndarray:
    """Fallback Python loop for release smoothing (no scipy)."""
    smoothed = np.empty_like(gain_reduction)
    smoothed[0] = gain_reduction[0]
    for i in range(1, len(gain_reduction)):
        if gain_reduction[i] < smoothed[i - 1]:
            smoothed[i] = gain_reduction[i]
        else:
            smoothed[i] = (
                release_coeff * smoothed[i - 1] + (1 - release_coeff) * gain_reduction[i]
            )
    return smoothed
