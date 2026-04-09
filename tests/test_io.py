"""Tests for WAV I/O operations."""

import numpy as np
import pytest

from voxlevel.io import float_to_int16, read_wav, write_wav


class TestReadWriteRoundtrip:
    def test_roundtrip_preserves_signal(self, tmp_path, tone_16k):
        path = str(tmp_path / "roundtrip.wav")
        write_wav(path, tone_16k, 16000)
        signal, sr = read_wav(path)

        assert sr == 16000
        assert len(signal) == len(tone_16k)
        # 16-bit quantization: ~1.5 LSB error from 32768/32767 asymmetry
        np.testing.assert_allclose(signal, tone_16k, atol=2 / 32768)

    def test_sample_rate_preserved(self, tmp_path):
        signal = np.zeros(8000, dtype=np.float64)
        path = str(tmp_path / "sr8k.wav")
        write_wav(path, signal, 8000)
        _, sr = read_wav(path)
        assert sr == 8000

    def test_empty_signal_roundtrip(self, tmp_path):
        signal = np.array([], dtype=np.float64)
        path = str(tmp_path / "empty.wav")
        write_wav(path, signal, 16000)
        result, sr = read_wav(path)
        assert len(result) == 0
        assert sr == 16000


class TestReadWavValidation:
    def test_rejects_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            read_wav("/nonexistent/file.wav")


class TestFloatToInt16:
    def test_zero_stays_zero(self):
        result = float_to_int16(np.array([0.0]))
        assert result[0] == 0

    def test_positive_full_scale(self):
        result = float_to_int16(np.array([1.0]))
        assert result[0] == 32767

    def test_negative_full_scale(self):
        result = float_to_int16(np.array([-1.0]))
        assert result[0] == -32767

    def test_clips_above_one(self):
        result = float_to_int16(np.array([1.5]))
        assert result[0] == 32767

    def test_clips_below_minus_one(self):
        result = float_to_int16(np.array([-1.5]))
        assert result[0] == -32767

    def test_clipping_logs_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="voxlevel.io"):
            float_to_int16(np.array([1.5, -0.5]))
        assert "exceeds 1.0" in caplog.text
