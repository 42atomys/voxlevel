"""voxlevel: Normalize WAV or PCM voice recordings to a consistent target dB level."""

from importlib.metadata import PackageNotFoundError, version

import numpy as np

from voxlevel.io import AudioFormat

__all__ = ["AudioFormat", "__version__", "normalize"]

try:
    __version__ = version("voxlevel")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"


def normalize(
    source: str | np.ndarray,
    output: str | None = None,
    *,
    sample_rate: int = 16000,
    target_db: float = -6.0,
    max_gain_db: float = 30.0,
    **kwargs: float,
) -> np.ndarray:
    """Normalize a WAV or PCM file, or raw float audio, to a consistent target dB level.

    Args:
        source: Path to a WAV or PCM file, or a 1D numpy float array of samples
            in [-1, 1]. Format is detected from the file extension (.wav / .pcm).
        output: If provided, write the result to this file path. Format is
            detected from the extension. For file-to-file, use the same extension
            as the input to preserve format.
        sample_rate: Sample rate in Hz. Used when source is a numpy array or a
            PCM file (which has no header). Ignored for WAV input (read from header).
        target_db: Target output level in dB (default: -6.0). Both the AGC
            and limiter target this level for maximum leveling consistency.
        max_gain_db: Maximum gain boost in dB to prevent noise explosion (default: 30.0).
        **kwargs: Additional DSP tuning parameters forwarded to the processing
            pipeline. See ``voxlevel.pipeline.process`` for available options
            (e.g. ``rms_window_ms``, ``smooth_window_ms``, ``lookahead_ms``).

    Returns:
        Processed audio as float64 numpy array.
    """
    from voxlevel.io import read_audio, write_audio
    from voxlevel.pipeline import process

    if isinstance(source, str):
        signal, sample_rate = read_audio(source, sample_rate)
    elif isinstance(source, np.ndarray):
        if source.ndim != 1:
            raise ValueError(f"source array must be 1D (mono), got {source.ndim}D")
        if np.iscomplexobj(source):
            raise TypeError("source array must be real-valued, got complex dtype")
        signal = source.astype(np.float64)
    else:
        raise TypeError(
            f"source must be a file path (str) or numpy array, got {type(source)}"
        )

    result = process(
        signal, sample_rate, target_db=target_db, max_gain_db=max_gain_db, **kwargs
    )

    if output is not None:
        write_audio(output, result, sample_rate)

    return result
