"""Tests for the lookahead limiter."""

import numpy as np

from voxlevel.limiter import lookahead_limiter


class TestLookaheadLimiter:
    def test_signal_below_threshold_unchanged(self):
        """Signal entirely below threshold should pass through unchanged."""
        signal = np.ones(16000) * 0.1
        result = lookahead_limiter(signal, 16000, threshold_db=-6.0)
        np.testing.assert_allclose(result, signal, atol=1e-6)

    def test_peaks_limited(self):
        """Output peaks must not exceed the threshold."""
        t = np.linspace(0, 1, 16000, endpoint=False)
        signal = 0.9 * np.sin(2 * np.pi * 440 * t)
        threshold_db = -6.0
        threshold_linear = 10.0 ** (threshold_db / 20.0)

        result = lookahead_limiter(signal, 16000, threshold_db=threshold_db)
        assert np.max(np.abs(result)) <= threshold_linear + 1e-6

    def test_preserves_length(self, tone_16k):
        result = lookahead_limiter(tone_16k, 16000)
        assert len(result) == len(tone_16k)

    def test_empty_signal(self):
        result = lookahead_limiter(np.array([]), 16000)
        assert len(result) == 0

    def test_silence_unchanged(self, silence_16k):
        result = lookahead_limiter(silence_16k, 16000)
        np.testing.assert_array_equal(result, 0.0)

    def test_single_spike_limited(self):
        """A single sample spike should be caught by lookahead."""
        signal = np.zeros(16000)
        signal[8000] = 0.9  # spike in the middle
        threshold_db = -12.0
        threshold_linear = 10.0 ** (threshold_db / 20.0)

        result = lookahead_limiter(signal, 16000, threshold_db=threshold_db)
        assert np.max(np.abs(result)) <= threshold_linear + 1e-6
