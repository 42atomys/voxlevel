"""Voice Activity Detection using Silero-VAD."""

import numpy as np

_vad_model = None


def _get_model():
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad(onnx=True)
    return _vad_model


def detect_speech(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return a boolean mask (per-sample) indicating speech activity.

    Uses Silero-VAD to detect speech segments, then expands the mask
    to cover the full signal length at sample resolution.
    """
    import torch
    from silero_vad import get_speech_timestamps

    if len(signal) == 0:
        return np.zeros(0, dtype=bool)

    model = _get_model()

    # Silero expects a 1D float32 torch tensor, values in [-1, 1]
    wav_tensor = torch.from_numpy(signal.astype(np.float32))

    timestamps = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=sample_rate,
        threshold=0.3,
        min_speech_duration_ms=100,
        min_silence_duration_ms=100,
        speech_pad_ms=60,
    )

    mask = np.zeros(len(signal), dtype=bool)
    for ts in timestamps:
        mask[ts["start"]:ts["end"]] = True

    return mask
