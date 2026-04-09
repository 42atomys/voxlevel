"""Tests for the processing pipeline."""

import numpy as np

from voxlevel.pipeline import process


class TestProcess:
    def test_empty_signal(self):
        result = process(np.array([]), 16000)
        assert len(result) == 0

    def test_preserves_length(self, tone_16k):
        result = process(tone_16k, 16000)
        assert len(result) == len(tone_16k)

    def test_output_is_float64(self, tone_16k):
        result = process(tone_16k, 16000)
        assert result.dtype == np.float64

    def test_silence_stays_quiet(self, silence_16k):
        result = process(silence_16k, 16000)
        assert np.max(np.abs(result)) < 0.01

    def test_custom_parameters(self, tone_16k):
        """Verify custom DSP parameters are accepted without error."""
        result = process(
            tone_16k,
            16000,
            target_db=-12.0,
            max_gain_db=20.0,
            rms_window_ms=200.0,
            smooth_window_ms=100.0,
            lookahead_ms=3.0,
            limiter_release_ms=30.0,
        )
        assert len(result) == len(tone_16k)
