import numpy as np
import pytest

import voxlevel


class TestNormalize:
    def test_from_array(self, tone_16k):
        result = voxlevel.normalize(tone_16k, sample_rate=16000)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64
        assert len(result) == len(tone_16k)

    def test_from_file(self, tmp_wav):
        result = voxlevel.normalize(tmp_wav)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_writes_output_file(self, tmp_wav, tmp_path):
        out_path = str(tmp_path / "out.wav")
        voxlevel.normalize(tmp_wav, out_path)
        from voxlevel.io import read_wav

        signal, sr = read_wav(out_path)
        assert len(signal) > 0
        assert sr == 16000

    def test_kwargs_forwarded(self, tone_16k):
        result = voxlevel.normalize(
            tone_16k,
            sample_rate=16000,
            rms_window_ms=200.0,
            smooth_window_ms=100.0,
        )
        assert len(result) == len(tone_16k)

    def test_rejects_2d_array(self):
        with pytest.raises(ValueError, match="1D"):
            voxlevel.normalize(np.zeros((2, 100)), sample_rate=16000)

    def test_rejects_complex_array(self):
        with pytest.raises(TypeError, match="complex"):
            voxlevel.normalize(np.zeros(100, dtype=np.complex128), sample_rate=16000)

    def test_rejects_invalid_type(self):
        with pytest.raises(TypeError, match="file path"):
            voxlevel.normalize(42)

    def test_from_pcm_file(self, tmp_pcm):
        result = voxlevel.normalize(tmp_pcm)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_writes_pcm_output(self, tmp_pcm, tmp_path):
        out_path = str(tmp_path / "out.pcm")
        voxlevel.normalize(tmp_pcm, out_path)
        from voxlevel.io import read_pcm

        signal, sr = read_pcm(out_path)
        assert len(signal) > 0
        assert sr == 16000

    def test_array_to_pcm_output(self, tone_16k, tmp_path):
        out_path = str(tmp_path / "out.pcm")
        voxlevel.normalize(tone_16k, out_path, sample_rate=16000)
        from voxlevel.io import read_pcm

        signal, sr = read_pcm(out_path)
        assert len(signal) == len(tone_16k)

    def test_version_exists(self):
        assert hasattr(voxlevel, "__version__")
        assert isinstance(voxlevel.__version__, str)
