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
        gain_reduction = np.min(windows[:len(gain_reduction)], axis=1)

    # Smooth the gain reduction: attack is instant, release is exponential
    # This loop is sequential by nature (IIR filter) but is on gain_reduction
    # which changes infrequently, so it's fast in practice
    smoothed = np.empty_like(gain_reduction)
    smoothed[0] = gain_reduction[0]
    for i in range(1, len(gain_reduction)):
        if gain_reduction[i] < smoothed[i - 1]:
            smoothed[i] = gain_reduction[i]
        else:
            smoothed[i] = release_coeff * smoothed[i - 1] + (1 - release_coeff) * gain_reduction[i]

    return signal * smoothed
