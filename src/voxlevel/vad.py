"""Voice Activity Detection using Silero-VAD ONNX model.

Loads the ONNX model bundled with the silero-vad package and runs inference
via onnxruntime. This avoids importing silero-vad's Python code (which
pulls in torch) while still using the same trained model.
"""

from __future__ import annotations

import threading
from importlib import resources

import numpy as np
import onnxruntime

_SAMPLE_RATES = (8000, 16000)
_lock = threading.Lock()
_session: onnxruntime.InferenceSession | None = None


def _get_session() -> onnxruntime.InferenceSession:
    """Lazily load the Silero VAD ONNX model (thread-safe)."""
    global _session
    if _session is not None:
        return _session
    with _lock:
        if _session is not None:
            return _session
        model_path = str(
            resources.files("silero_vad.data").joinpath("silero_vad.onnx")
        )
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        _session = onnxruntime.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        return _session


def _run_model(
    session: onnxruntime.InferenceSession,
    chunk: np.ndarray,
    state: np.ndarray,
    context: np.ndarray,
    sample_rate: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run a single inference step on a 512-sample chunk.

    Returns (speech_probability, new_state, new_context).
    """
    context_size = 64 if sample_rate == 16000 else 32

    # Prepend context to chunk: shape [1, context_size + chunk_size]
    x = np.concatenate([context, chunk.reshape(1, -1)], axis=1).astype(np.float32)

    ort_inputs = {
        "input": x,
        "state": state,
        "sr": np.array(sample_rate, dtype=np.int64),
    }
    out, new_state = session.run(None, ort_inputs)

    new_context = x[:, -context_size:]
    prob = float(out.squeeze())
    return prob, new_state, new_context


def detect_speech(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return a boolean mask (per-sample) indicating speech activity.

    Uses the Silero-VAD ONNX model to compute per-chunk speech probabilities,
    then applies threshold-based detection with hysteresis to identify speech
    segments.

    Args:
        signal: 1D float audio signal.
        sample_rate: Must be 8000 or 16000.

    Returns:
        Boolean array of same length as signal, True where speech is detected.
    """
    if sample_rate not in _SAMPLE_RATES:
        raise ValueError(
            f"voxlevel requires {_SAMPLE_RATES} Hz audio, got {sample_rate} Hz"
        )

    if len(signal) == 0:
        return np.zeros(0, dtype=bool)

    timestamps = _get_speech_timestamps(
        signal.astype(np.float32),
        sample_rate,
        threshold=0.3,
        neg_threshold=0.15,
        min_speech_duration_ms=100,
        min_silence_duration_ms=100,
        speech_pad_ms=60,
    )

    mask = np.zeros(len(signal), dtype=bool)
    for ts in timestamps:
        mask[ts["start"] : ts["end"]] = True

    return mask


def _get_speech_timestamps(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> list[dict[str, int]]:
    """Detect speech segments and return their sample-level boundaries.

    Reimplements silero-vad's get_speech_timestamps in pure numpy, covering
    the subset of features voxlevel needs (no max_speech_duration, no
    visualization, no seconds output).
    """
    session = _get_session()
    window_size = 512 if sample_rate == 16000 else 256
    context_size = 64 if sample_rate == 16000 else 32

    min_speech_samples = sample_rate * min_speech_duration_ms / 1000
    min_silence_samples = sample_rate * min_silence_duration_ms / 1000
    speech_pad_samples = sample_rate * speech_pad_ms / 1000

    audio_length = len(audio)

    # -- Compute per-chunk speech probabilities --
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, context_size), dtype=np.float32)
    speech_probs: list[float] = []

    for start in range(0, audio_length, window_size):
        chunk = audio[start : start + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)))
        prob, state, context = _run_model(session, chunk, state, context, sample_rate)
        speech_probs.append(prob)

    # -- Find speech segments via threshold + hysteresis --
    triggered = False
    speeches: list[dict[str, int]] = []
    current_speech: dict[str, int] = {}
    temp_end = 0

    for i, prob in enumerate(speech_probs):
        cur_sample = window_size * i

        if prob >= threshold and temp_end:
            temp_end = 0

        if prob >= threshold and not triggered:
            triggered = True
            current_speech["start"] = cur_sample
            continue

        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample

            if cur_sample - temp_end < min_silence_samples:
                continue

            current_speech["end"] = temp_end
            if current_speech["end"] - current_speech["start"] > min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            temp_end = 0
            triggered = False

    # Handle speech that extends to the end of the audio
    if current_speech and (audio_length - current_speech["start"]) > min_speech_samples:
        current_speech["end"] = audio_length
        speeches.append(current_speech)

    # -- Apply padding --
    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - silence_duration // 2)
                )
            else:
                speech["end"] = int(
                    min(audio_length, speech["end"] + speech_pad_samples)
                )
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(min(audio_length, speech["end"] + speech_pad_samples))

    return speeches
