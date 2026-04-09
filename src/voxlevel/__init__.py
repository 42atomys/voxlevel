"""voxlevel: Normalize WAV voice recordings to a consistent target dB level."""

import numpy as np

from voxlevel.io import float_to_int16, read_wav, write_wav
from voxlevel.pipeline import process


def normalize(
    input: str | np.ndarray,
    output: str | None = None,
    sample_rate: int = 16000,
    target_db: float = -6.0,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Normalize a WAV file or raw float32/64 audio to a consistent target dB level.

    Args:
        input: Path to a WAV file, or a numpy float array of samples in [-1, 1].
        output: If provided, write the result to this WAV file path.
        sample_rate: Sample rate in Hz. Only used when input is a numpy array.
            Ignored when input is a file path (read from the WAV header).
        target_db: Target output level in dB (default: -6.0). Both the AGC
            and limiter target this level for maximum leveling consistency.
        max_gain_db: Maximum gain boost in dB to prevent noise explosion (default: 30.0).

    Returns:
        Processed audio as float64 numpy array in [-1, 1].
    """
    if isinstance(input, str):
        signal, sample_rate = read_wav(input)
    elif isinstance(input, np.ndarray):
        if input.ndim != 1:
            raise ValueError(f"input array must be 1D (mono), got {input.ndim}D")
        if np.iscomplexobj(input):
            raise TypeError("input array must be real-valued, got complex dtype")
        signal = input.astype(np.float64)
    else:
        raise TypeError(f"input must be a file path (str) or numpy array, got {type(input)}")

    result = process(signal, sample_rate, target_db=target_db, max_gain_db=max_gain_db)

    if output is not None:
        write_wav(output, result, sample_rate)

    return result
