"""Tests for Voice Activity Detection."""

import numpy as np
import pytest

from voxlevel.vad import detect_speech


class TestDetectSpeech:
    def test_silence_no_speech(self, silence_16k):
        mask = detect_speech(silence_16k, 16000)
        assert mask.dtype == bool
        assert len(mask) == len(silence_16k)
        assert not mask.any()

    def test_output_length(self, tone_16k):
        mask = detect_speech(tone_16k, 16000)
        assert len(mask) == len(tone_16k)

    def test_empty_signal(self):
        mask = detect_speech(np.array([]), 16000)
        assert len(mask) == 0

    def test_rejects_invalid_sample_rate(self, tone_16k):
        with pytest.raises(ValueError, match="Hz"):
            detect_speech(tone_16k, 44100)

    def test_accepts_8khz(self):
        signal = np.zeros(8000, dtype=np.float64)
        mask = detect_speech(signal, 8000)
        assert len(mask) == 8000
