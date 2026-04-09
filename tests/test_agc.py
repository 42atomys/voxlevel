"""Tests for Automatic Gain Control."""

import numpy as np

from voxlevel.agc import compute_gain_envelope, compute_rms_envelope


class TestRMSEnvelope:
    def test_constant_signal(self):
        """RMS of a constant signal should equal its absolute value."""
        signal = np.ones(16000) * 0.5
        rms = compute_rms_envelope(signal, 16000, window_ms=400.0)
        # Interior samples should be ~0.5
        assert abs(rms[8000] - 0.5) < 0.01

    def test_silence(self):
        rms = compute_rms_envelope(np.zeros(16000), 16000)
        np.testing.assert_array_equal(rms, 0.0)

    def test_output_length(self, tone_16k):
        rms = compute_rms_envelope(tone_16k, 16000)
        assert len(rms) == len(tone_16k)

    def test_empty_signal(self):
        rms = compute_rms_envelope(np.array([]), 16000)
        assert len(rms) == 0

    def test_all_positive(self, tone_16k):
        rms = compute_rms_envelope(tone_16k, 16000)
        assert np.all(rms >= 0)


class TestGainEnvelope:
    def test_unity_gain_on_silence(self):
        """No speech detected: gain should be ~1.0 everywhere (don't amplify noise)."""
        signal = np.zeros(16000)
        speech_mask = np.zeros(16000, dtype=bool)
        gain = compute_gain_envelope(signal, 16000, speech_mask)
        np.testing.assert_allclose(gain, 1.0, atol=1e-10)

    def test_gain_capped_at_max(self):
        """Very quiet signal should not get gain above max_gain_db."""
        signal = np.ones(16000) * 1e-6
        speech_mask = np.ones(16000, dtype=bool)
        max_gain_db = 20.0
        max_gain_linear = 10.0 ** (max_gain_db / 20.0)
        gain = compute_gain_envelope(signal, 16000, speech_mask, max_gain_db=max_gain_db)
        assert np.all(gain <= max_gain_linear + 0.01)

    def test_output_length(self, tone_16k):
        speech_mask = np.ones(len(tone_16k), dtype=bool)
        gain = compute_gain_envelope(tone_16k, 16000, speech_mask)
        assert len(gain) == len(tone_16k)

    def test_quiet_signal_gets_boosted(self):
        """A quiet signal should receive gain > 1."""
        signal = np.ones(16000) * 0.001
        speech_mask = np.ones(16000, dtype=bool)
        gain = compute_gain_envelope(signal, 16000, speech_mask, target_db=-6.0)
        assert np.mean(gain) > 1.0

    def test_loud_signal_gets_reduced(self):
        """A loud signal should receive gain < 1."""
        signal = np.ones(16000) * 0.9
        speech_mask = np.ones(16000, dtype=bool)
        gain = compute_gain_envelope(signal, 16000, speech_mask, target_db=-20.0)
        assert np.mean(gain) < 1.0
