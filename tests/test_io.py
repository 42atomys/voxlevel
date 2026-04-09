import os

import numpy as np
import pytest

from voxlevel.io import (
    detect_format,
    float_to_int16,
    read_audio,
    read_pcm,
    read_wav,
    write_audio,
    write_pcm,
    write_wav,
)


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


class TestPcmRoundtrip:
    def test_roundtrip_preserves_signal(self, tmp_path, tone_16k):
        path = str(tmp_path / "roundtrip.pcm")
        write_pcm(path, tone_16k, 16000)
        signal, sr = read_pcm(path)

        assert sr == 16000
        assert len(signal) == len(tone_16k)
        np.testing.assert_allclose(signal, tone_16k, atol=2 / 32768)

    def test_sample_rate_passthrough(self, tmp_path, tone_16k):
        path = str(tmp_path / "sr8k.pcm")
        write_pcm(path, tone_16k, 8000)
        _, sr = read_pcm(path, sample_rate=8000)
        assert sr == 8000

    def test_rejects_empty_file(self, tmp_path):
        path = str(tmp_path / "empty.pcm")
        open(path, "wb").close()
        with pytest.raises(ValueError, match="empty"):
            read_pcm(path)

    def test_rejects_odd_byte_count(self, tmp_path):
        path = str(tmp_path / "odd.pcm")
        with open(path, "wb") as f:
            f.write(b"\x00\x01\x02")
        with pytest.raises(ValueError, match="odd byte count"):
            read_pcm(path)

    def test_file_is_headerless(self, tmp_path, tone_16k):
        path = str(tmp_path / "raw.pcm")
        write_pcm(path, tone_16k, 16000)
        file_size = os.path.getsize(path)
        assert file_size == len(tone_16k) * 2


class TestDetectFormat:
    def test_wav(self):
        assert detect_format("file.wav") == "wav"

    def test_pcm(self):
        assert detect_format("file.pcm") == "pcm"

    def test_case_insensitive(self):
        assert detect_format("file.WAV") == "wav"
        assert detect_format("file.PCM") == "pcm"

    def test_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unsupported"):
            detect_format("file.mp3")


class TestReadWriteAudioDispatch:
    def test_dispatches_wav(self, tmp_path, tone_16k):
        path = str(tmp_path / "test.wav")
        write_audio(path, tone_16k, 16000)
        signal, sr = read_audio(path)
        assert sr == 16000
        np.testing.assert_allclose(signal, tone_16k, atol=2 / 32768)

    def test_dispatches_pcm(self, tmp_path, tone_16k):
        path = str(tmp_path / "test.pcm")
        write_audio(path, tone_16k, 16000)
        signal, sr = read_audio(path)
        assert sr == 16000
        np.testing.assert_allclose(signal, tone_16k, atol=2 / 32768)

    def test_rejects_unknown_extension_read(self, tmp_path):
        path = str(tmp_path / "test.mp3")
        with pytest.raises(ValueError, match="Unsupported"):
            read_audio(path)

    def test_rejects_unknown_extension_write(self, tmp_path, tone_16k):
        path = str(tmp_path / "test.mp3")
        with pytest.raises(ValueError, match="Unsupported"):
            write_audio(path, tone_16k, 16000)


class TestFloatToInt16:
    def test_zero_stays_zero(self):
        assert float_to_int16(np.array([0.0]))[0] == 0

    def test_positive_full_scale(self):
        assert float_to_int16(np.array([1.0]))[0] == 32767

    def test_negative_full_scale(self):
        assert float_to_int16(np.array([-1.0]))[0] == -32767

    def test_clips_above_one(self):
        assert float_to_int16(np.array([1.5]))[0] == 32767

    def test_clips_below_minus_one(self):
        assert float_to_int16(np.array([-1.5]))[0] == -32767

    def test_clipping_logs_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="voxlevel.io"):
            float_to_int16(np.array([1.5, -0.5]))
        assert "exceeds 1.0" in caplog.text
