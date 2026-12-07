"""Audio processing utilities: decoding, resampling, loudness, silence and waveform extraction."""
import io

import numpy as np

SR = 16000


def decode(data: bytes) -> np.ndarray:
    """Decode any container (webm/ogg/mp3/wav/m4a) to 16 kHz mono float32 via PyAV/FFmpeg."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks = []
    with av.open(io.BytesIO(data), mode="r") as container:
        for frame in container.decode(audio=0):
            frame.pts = None
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def analyze(audio: np.ndarray, sr: int = SR) -> dict:
    if audio.size == 0:
        return {"duration_s": 0}
    frame = int(0.03 * sr)
    n = len(audio) // frame
    frames = audio[: n * frame].reshape(n, frame) if n else audio.reshape(1, -1)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    db = 20 * np.log10(rms + 1e-9)
    silence = float((db < -40).mean())
    zcr = float((np.abs(np.diff(np.sign(audio))) > 0).mean())
    wave = np.abs(audio[: (len(audio) // 200) * 200].reshape(200, -1)).max(axis=1) if len(audio) >= 200 else np.abs(audio)
    return {
        "duration_s": round(len(audio) / sr, 2),
        "sample_rate": sr,
        "rms_db": round(float(20 * np.log10(np.sqrt((audio ** 2).mean()) + 1e-9)), 1),
        "peak": round(float(np.abs(audio).max()), 3),
        "silence_ratio": round(silence, 3),
        "zero_crossing_rate": round(zcr, 4),
        "waveform": [round(float(x), 3) for x in wave],
    }


def to_wav(audio: np.ndarray, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
