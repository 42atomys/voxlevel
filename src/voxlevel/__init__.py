"""voxlevel: Normalize WAV voice recordings to a consistent target dB level."""

from importlib.metadata import PackageNotFoundError, version

import numpy as np

__all__ = ["__version__", "normalize"]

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
    """Normalize a WAV file or raw float audio to a consistent target dB level.

    Args:
        source: Path to a WAV file, or a 1D numpy float array of samples in [-1, 1].
        output: If provided, write the result to this WAV file path.
        sample_rate: Sample rate in Hz. Only used when source is a numpy array.
            Ignored when source is a file path (read from the WAV header).
        target_db: Target output level in dB (default: -6.0). Both the AGC
            and limiter target this level for maximum leveling consistency.
        max_gain_db: Maximum gain boost in dB to prevent noise explosion (default: 30.0).
        **kwargs: Additional DSP tuning parameters forwarded to the processing
            pipeline. See ``voxlevel.pipeline.process`` for available options
            (e.g. ``rms_window_ms``, ``smooth_window_ms``, ``lookahead_ms``).

    Returns:
        Processed audio as float64 numpy array.
    """
    from voxlevel.io import read_wav, write_wav
    from voxlevel.pipeline import process

    if isinstance(source, str):
        signal, sample_rate = read_wav(source)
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
        write_wav(output, result, sample_rate)

    return result
