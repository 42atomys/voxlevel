import numpy as np


def lookahead_limiter(
    signal: np.ndarray,
    sample_rate: int,
    threshold_db: float = -6.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 50.0,
) -> np.ndarray:
    """Prevent the signal from exceeding threshold_db.

    The lookahead propagates gain reduction backward so limiting starts
    before the peak arrives, reducing transient distortion.
    """
    if len(signal) == 0:
        return signal.copy()

    threshold = 10.0 ** (threshold_db / 20.0)
    lookahead = int(sample_rate * lookahead_ms / 1000.0)
    release_coeff = np.exp(-1.0 / (sample_rate * release_ms / 1000.0))

    abs_signal = np.abs(signal)
    gain_reduction = np.where(
        abs_signal > threshold,
        threshold / np.maximum(abs_signal, 1e-10),
        1.0,
    )

    # Lookahead: minimum filter over a forward window
    from numpy.lib.stride_tricks import sliding_window_view

    if lookahead > 1 and lookahead < len(gain_reduction):
        padded = np.pad(gain_reduction, (0, lookahead), mode="edge")
        windows = sliding_window_view(padded, lookahead + 1)
        gain_reduction = np.min(windows[: len(gain_reduction)], axis=1)

    if np.all(gain_reduction >= 1.0 - 1e-10):
        return signal.copy()

    # Instant attack, exponential release: y[n] = min(x[n], a*y[n-1] + (1-a)*x[n])
    smoothed = _smooth_release(gain_reduction, release_coeff)

    return signal * smoothed


def _smooth_release(gain_reduction: np.ndarray, release_coeff: float) -> np.ndarray:
    try:
        return _smooth_release_lfilter(gain_reduction, release_coeff)
    except ImportError:
        return _smooth_release_loop(gain_reduction, release_coeff)


def _smooth_release_lfilter(gain_reduction: np.ndarray, release_coeff: float) -> np.ndarray:
    # Iterative fixed-point: lfilter for release, np.minimum for attack (2-3 passes)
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
