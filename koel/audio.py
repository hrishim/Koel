import io
import wave

import numpy as np


def crossfade_join(wav_clips: list[bytes], crossfade_ms: int = 50) -> bytes:
    """Join WAV clips with a linear cross-fade between each adjacent pair."""
    if not wav_clips:
        raise ValueError("No clips to join")
    if len(wav_clips) == 1:
        return wav_clips[0]

    result_arr, sr = _wav_to_numpy(wav_clips[0])
    xf_samples = int(sr * crossfade_ms / 1000)

    for clip_bytes in wav_clips[1:]:
        next_arr, _ = _wav_to_numpy(clip_bytes)
        xf = min(xf_samples, len(result_arr), len(next_arr))
        if xf > 0:
            fade_out = np.linspace(1.0, 0.0, xf)
            fade_in  = np.linspace(0.0, 1.0, xf)
            overlap  = result_arr[-xf:] * fade_out + next_arr[:xf] * fade_in
            result_arr = np.concatenate([result_arr[:-xf], overlap, next_arr[xf:]])
        else:
            result_arr = np.concatenate([result_arr, next_arr])

    return _numpy_to_wav(result_arr, sr)


def encode(wav_bytes: bytes, output_format: str) -> bytes:
    """Convert WAV bytes to the requested output format."""
    if output_format == "wav":
        return wav_bytes
    if output_format == "mp3":
        from pydub import AudioSegment
        seg = AudioSegment.from_wav(io.BytesIO(wav_bytes))
        buf = io.BytesIO()
        seg.export(buf, format="mp3")
        return buf.getvalue()
    raise ValueError(f"Unsupported output format: {output_format!r}. Use 'wav' or 'mp3'.")


def apply_speed(wav_bytes: bytes, speed: float) -> bytes:
    """Change playback speed by rewriting the WAV frame rate. Also shifts pitch."""
    if speed == 1.0:
        return wav_bytes
    arr, sr = _wav_to_numpy(wav_bytes)
    return _numpy_to_wav(arr, int(sr * speed))


def apply_volume(wav_bytes: bytes, volume_db: float) -> bytes:
    """Apply a uniform gain in dB. Positive = louder, negative = quieter."""
    if volume_db == 0.0:
        return wav_bytes
    arr, sr = _wav_to_numpy(wav_bytes)
    gain = 10 ** (volume_db / 20)
    return _numpy_to_wav((arr * gain).clip(-1.0, 1.0), sr)


def _wav_to_numpy(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf) as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, sr


def _numpy_to_wav(arr: np.ndarray, sample_rate: int) -> bytes:
    pcm = (arr * 32768).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
