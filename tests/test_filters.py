"""Tests for audio preprocessing filters."""

import numpy as np

from voxlevel.filters import highpass_filter, remove_dc


class TestRemoveDC:
    def test_removes_offset(self):
        signal = np.ones(100) * 0.5
        result = remove_dc(signal)
        assert abs(np.mean(result)) < 1e-10

    def test_preserves_zero_mean(self, tone_16k):
        result = remove_dc(tone_16k)
        np.testing.assert_allclose(result, tone_16k, atol=1e-10)

    def test_empty_signal(self):
        result = remove_dc(np.array([]))
        assert len(result) == 0


class TestHighpassFilter:
    def test_attenuates_dc(self):
        """A constant (0Hz) signal should be significantly attenuated."""
        dc = np.ones(16000) * 0.5
        result = highpass_filter(dc, 16000, cutoff_hz=80.0)
        # FIR edge effects prevent full attenuation; interior should be small
        interior = result[1000:-1000]
        assert np.max(np.abs(interior)) < 0.05

    def test_passes_high_frequency(self):
        """A 1kHz tone should pass through with minimal attenuation."""
        t = np.linspace(0, 1, 16000, endpoint=False)
        tone_1k = np.sin(2 * np.pi * 1000 * t)
        result = highpass_filter(tone_1k, 16000, cutoff_hz=80.0)
        # Energy should be mostly preserved (allow some edge loss)
        input_energy = np.sum(tone_1k**2)
        output_energy = np.sum(result**2)
        assert output_energy / input_energy > 0.9

    def test_attenuates_low_frequency(self):
        """A 20Hz tone should be significantly attenuated."""
        t = np.linspace(0, 1, 16000, endpoint=False)
        tone_20hz = np.sin(2 * np.pi * 20 * t)
        result = highpass_filter(tone_20hz, 16000, cutoff_hz=80.0)
        input_energy = np.sum(tone_20hz**2)
        output_energy = np.sum(result**2)
        assert output_energy / input_energy < 0.3

    def test_preserves_length(self, tone_16k):
        result = highpass_filter(tone_16k, 16000)
        assert len(result) == len(tone_16k)

    def test_very_short_signal(self):
        result = highpass_filter(np.array([0.5, -0.5]), 16000)
        assert len(result) == 2

    def test_empty_signal(self):
        result = highpass_filter(np.array([]), 16000)
        assert len(result) == 0
